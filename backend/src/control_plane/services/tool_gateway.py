"""Tenant-scoped control-plane runtime tool gateway."""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable, Mapping
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from time import perf_counter
from typing import Any, cast
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.config import settings
from control_plane.db.models.call import Call, CallToolLog, HandoffRequest
from control_plane.db.models.integration import EstablishmentCrmBinding
from control_plane.schemas.tools import ToolExecutionRequest, ToolExecutionResponse
from control_plane.services.call_policy import (
    CallPolicyBindingError,
    resolve_call_policy_version,
)
from control_plane.services.crm_adapter import (
    CrmAdapter,
    CrmAdapterError,
    crm_adapter_from_settings,
)

logger = logging.getLogger(__name__)

# asyncio.timeout runs the handler in this task. A task-local marker keeps
# preflight reads distinct from mutation entry without sharing per-call state.
_crm_write_started: ContextVar[bool] = ContextVar("crm_write_started", default=False)

READ_TOOL_NAMES = frozenset(
    {
        "get_customer_by_phone",
        "get_customer_by_id",
        "get_customer_facts",
        "get_pending_tasks",
        "get_call_history",
        "get_last_call",
        "get_call_script",
        "get_objection_handler",
        "search_knowledge_base",
    }
)
WRITE_TOOL_NAMES = frozenset(
    {
        "request_handoff",
        "create_customer",
        "update_customer_info",
        "update_customer_status",
        "add_customer_fact",
        "create_task",
        "complete_task",
    }
)
UTILITY_TOOL_NAMES = frozenset({"calculate", "get_current_time", "format_date"})
MEDIA_CONTROL_TOOL_NAMES = frozenset({"wait_for_user", "end_call"})
REMOTE_TOOL_NAMES = READ_TOOL_NAMES | WRITE_TOOL_NAMES | UTILITY_TOOL_NAMES | MEDIA_CONTROL_TOOL_NAMES
DEFAULT_READ_ALLOWLIST = READ_TOOL_NAMES | UTILITY_TOOL_NAMES
LOCAL_TOOL_NAMES = frozenset({"request_handoff"}) | UTILITY_TOOL_NAMES | MEDIA_CONTROL_TOOL_NAMES
EXTERNAL_CRM_TOOL_NAMES = REMOTE_TOOL_NAMES - LOCAL_TOOL_NAMES

REDACTED_KEYS = frozenset(
    {
        "cpf",
        "document",
        "email",
        "phone",
        "phone_e164",
        "token",
        "authorization",
        "password",
        "secret",
    }
)


class ToolGatewayError(RuntimeError):
    """Expected tool gateway error with a public-safe code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


ToolHandler = Callable[[AsyncSession, Call, Mapping[str, object]], Awaitable[dict[str, object]]]


class ToolGateway:
    """Execute CRM/product tools without exposing tenant selection to the model."""

    def __init__(self, crm_adapter: CrmAdapter | None = None) -> None:
        self._crm_adapter = crm_adapter
        self._handlers: dict[str, ToolHandler] = {
            "calculate": self._calculate,
            "get_current_time": self._get_current_time,
            "format_date": self._format_date,
            "wait_for_user": self._media_control_unavailable,
            "end_call": self._media_control_unavailable,
            "request_handoff": self._request_handoff,
            "get_customer_by_phone": self._get_customer_by_phone,
            "get_customer_by_id": self._get_customer_by_id,
            "get_customer_facts": self._get_customer_facts,
            "get_pending_tasks": self._get_pending_tasks,
            "get_call_history": self._get_call_history,
            "get_last_call": self._get_last_call,
            "get_call_script": self._get_call_script,
            "get_objection_handler": self._get_objection_handler,
            "search_knowledge_base": self._search_knowledge_base,
            "create_customer": self._create_customer,
            "update_customer_info": self._update_customer_info,
            "update_customer_status": self._update_customer_status,
            "add_customer_fact": self._add_customer_fact,
            "create_task": self._create_task,
            "complete_task": self._complete_task,
        }

    async def execute(
        self, session: AsyncSession, request: ToolExecutionRequest, *, read_only: bool = False,
    ) -> ToolExecutionResponse:
        started = perf_counter()
        occurred_at = datetime.now(UTC)
        call = await self._resolve_call(session, request.call_id)
        call_id = call.id
        tool_name = request.tool_name
        audit_key = f"{call_id}:tool:{tool_name}:{request.invocation_id}"
        log, replay = await self._reserve_audit(session, call, request, audit_key, occurred_at)
        audit_id = log.id
        if replay:
            return self._replay_response(call_id, tool_name, log)

        outcome = "success"
        result: dict[str, object] | None = None
        error: str | None = None
        try:
            self._reject_model_tenant_args(request.arguments)
            await self._authorize_tool(session, call, request)
            if read_only and tool_name not in READ_TOOL_NAMES | UTILITY_TOOL_NAMES:
                raise ToolGatewayError("mutation_blocked_after_uncertainty", "only reconciliation reads are allowed")
            handler = self._handlers.get(request.tool_name)
            if handler is None:
                raise ToolGatewayError("tool_not_registered", "tool is not registered")
        except TimeoutError:
            outcome = "failure"
            error = "tool_timeout"
            result = {"success": False, "error": "tool_timeout"}
        except ToolGatewayError as exc:
            outcome = (
                "denied"
                if exc.code
                in {
                    "schema_hash_mismatch",
                    "tenant_argument",
                    "tool_not_allowed",
                    "crm_read_disabled",
                    "crm_write_disabled",
                    "call_policy_binding_invalid",
                    "operator_handoff_disabled",
                    "mutation_blocked_after_uncertainty",
                }
                else "failure"
            )
            error = exc.code
            result = {"success": False, "error": exc.code}
        except CrmAdapterError as exc:
            outcome = "failure"
            error = exc.code
            result = {
                "success": False,
                "error": exc.code,
                "unconfigured": exc.code == "crm_unconfigured",
            }
        except Exception as exc:
            logger.exception(
                "Tool execution failed unexpectedly",
                extra={
                    "call_id": call.id,
                    "tool_name": request.tool_name,
                    "invocation_id": request.invocation_id,
                    "trace_id": request.trace_id,
                    "error_type": exc.__class__.__name__,
                },
            )
            outcome = "failure"
            error = exc.__class__.__name__
            result = {"success": False, "error": "tool_execution_failed"}
        else:
            if tool_name in EXTERNAL_CRM_TOOL_NAMES:
                await session.commit()
            write_token = _crm_write_started.set(False)
            try:
                handler_args = dict(request.arguments)
                handler_args["_invocation_id"] = request.invocation_id
                handler_args["_trace_id"] = request.trace_id
                timeout = _tool_timeout_seconds(tool_name)
                async with asyncio.timeout(timeout):
                    result = await handler(session, call, handler_args)
            except TimeoutError:
                outcome = "failure"
                error = "tool_execution_uncertain" if _crm_write_started.get() else "tool_timeout"
                result = {"success": False, "error": error}
                if _crm_write_started.get():
                    result["uncertain"] = True
            except ToolGatewayError as exc:
                outcome = (
                    "denied"
                    if exc.code
                    in {
                        "schema_hash_mismatch",
                        "tenant_argument",
                        "tool_not_allowed",
                        "crm_read_disabled",
                        "crm_write_disabled",
                        "call_policy_binding_invalid",
                        "operator_handoff_disabled",
                    }
                    else "failure"
                )
                error = exc.code
                result = {"success": False, "error": exc.code}
            except CrmAdapterError as exc:
                outcome = "failure"
                error = "tool_execution_uncertain" if exc.uncertain else exc.code
                result = {"success": False, "error": error}
                if exc.uncertain:
                    result["uncertain"] = True
                else:
                    result["unconfigured"] = exc.code == "crm_unconfigured"
            except Exception as exc:
                logger.exception(
                    "Tool execution failed unexpectedly",
                    extra={
                        "call_id": call.id,
                        "tool_name": request.tool_name,
                        "invocation_id": request.invocation_id,
                        "trace_id": request.trace_id,
                        "error_type": exc.__class__.__name__,
                    },
                )
                outcome = "failure"
                if _crm_write_started.get():
                    error = "tool_execution_uncertain"
                    result = {"success": False, "error": error, "uncertain": True}
                else:
                    error = exc.__class__.__name__
                    result = {"success": False, "error": "tool_execution_failed"}
            finally:
                # Do not catch external cancellation: the committed reservation
                # already prevents redispatch, and the caller must stay cancelled.
                _crm_write_started.reset(write_token)

        duration_ms = int((perf_counter() - started) * 1000)
        log.outcome = outcome
        log.result = cast(dict[str, Any] | None, _redact_payload(result))
        log.error = error
        log.duration_ms = duration_ms
        if tool_name in EXTERNAL_CRM_TOOL_NAMES:
            try:
                await session.commit()
            except Exception:
                await session.rollback()
                return self._uncertain_response(
                    call_id=call_id,
                    tool_name=tool_name,
                    audit_id=audit_id,
                    occurred_at=occurred_at,
                )
        else:
            await session.flush()

        return ToolExecutionResponse(
            call_id=call_id,
            tool_name=tool_name,
            outcome=cast(Any, outcome),
            result=result,
            error=error,
            audit_id=audit_id,
            occurred_at=occurred_at,
        )

    def _replay_response(
        self, call_id: str, tool_name: str, log: CallToolLog
    ) -> ToolExecutionResponse:
        if log.outcome == "reserved" or log.error == "tool_execution_uncertain":
            return self._uncertain_response(
                call_id=call_id,
                tool_name=tool_name,
                audit_id=log.id,
                occurred_at=log.occurred_at,
            )
        return ToolExecutionResponse(
            call_id=call_id,
            tool_name=tool_name,
            outcome="duplicate",
            result=cast(dict[str, object] | None, log.result),
            error=log.error,
            audit_id=log.id,
            idempotent_replay=True,
            occurred_at=log.occurred_at,
        )

    def _uncertain_response(
        self,
        *,
        call_id: str,
        tool_name: str,
        audit_id: str,
        occurred_at: datetime,
    ) -> ToolExecutionResponse:
        return ToolExecutionResponse(
            call_id=call_id,
            tool_name=tool_name,
            outcome="failure",
            result={
                "success": False,
                "error": "tool_execution_uncertain",
                "uncertain": True,
            },
            error="tool_execution_uncertain",
            audit_id=audit_id,
            idempotent_replay=True,
            occurred_at=occurred_at,
        )

    async def _resolve_call(self, session: AsyncSession, call_id: str) -> Call:
        call = await session.scalar(select(Call).where(Call.id == call_id))
        if call is None:
            raise ToolGatewayError("call_not_found", "call not found")
        return call

    async def _reserve_audit(
        self,
        session: AsyncSession,
        call: Call,
        request: ToolExecutionRequest,
        audit_key: str,
        occurred_at: datetime,
    ) -> tuple[CallToolLog, bool]:
        existing = await session.scalar(
            select(CallToolLog).where(CallToolLog.idempotency_key == audit_key)
        )
        if existing is not None:
            return existing, True
        log = CallToolLog(
            id=f"tl_{uuid4().hex[:12]}",
            call_id=call.id,
            tool_name=request.tool_name,
            invocation_id=request.invocation_id,
            trace_id=request.trace_id,
            schema_hash=request.schema_hash,
            outcome="reserved",
            arguments=cast(dict[str, Any], _redact_payload(request.arguments)),
            result=None,
            error=None,
            occurred_at=occurred_at,
            duration_ms=None,
            idempotency_key=audit_key,
        )
        try:
            async with session.begin_nested():
                session.add(log)
                await session.flush()
        except IntegrityError:
            existing = await session.scalar(
                select(CallToolLog).where(CallToolLog.idempotency_key == audit_key)
            )
            if existing is not None:
                return existing, True
            raise
        return log, False

    async def _authorize_tool(
        self, session: AsyncSession, call: Call, request: ToolExecutionRequest
    ) -> None:
        tool_name = request.tool_name
        if tool_name not in REMOTE_TOOL_NAMES:
            raise ToolGatewayError("tool_not_registered", "tool is not registered")
        if tool_name in READ_TOOL_NAMES and not settings.crm_tools_read_enabled:
            raise ToolGatewayError("crm_read_disabled", "CRM read tools are disabled")
        if tool_name in WRITE_TOOL_NAMES - LOCAL_TOOL_NAMES and not settings.crm_tools_write_enabled:
            raise ToolGatewayError("crm_write_disabled", "CRM write tools are disabled")
        try:
            version = await resolve_call_policy_version(
                session,
                establishment_id=str(call.establishment_id),
                agent_id=call.agent_id,
                agent_version_id=call.agent_version_id,
            )
        except CallPolicyBindingError as exc:
            raise ToolGatewayError(
                "call_policy_binding_invalid",
                "call policy binding is invalid",
            ) from exc
        if call.agent_version_id is None:
            allowlist = DEFAULT_READ_ALLOWLIST
            schema_hashes: Mapping[str, object] = {}
        else:
            assert version is not None
            tools_config = version.tools_config
            allowlist = _tool_allowlist(tools_config)
            schema_hashes = _schema_hashes(tools_config)
        if tool_name not in allowlist:
            raise ToolGatewayError("tool_not_allowed", "tool is not allowed for this agent version")
        expected_hash = schema_hashes.get(tool_name)
        if isinstance(expected_hash, str) and expected_hash:
            if request.schema_hash != expected_hash:
                raise ToolGatewayError("schema_hash_mismatch", "tool schema hash is not pinned")

    def _reject_model_tenant_args(self, arguments: Mapping[str, object]) -> None:
        forbidden = {"tenant_id", "establishment_id", "organization_id", "org_id"}
        if any(key in arguments for key in forbidden):
            raise ToolGatewayError("tenant_argument", "tenant is derived from the call")

    async def _calculate(
        self, session: AsyncSession, call: Call, arguments: Mapping[str, object],
    ) -> dict[str, object]:
        operation, left, right = arguments.get("operation"), arguments.get("a"), arguments.get("b")
        if (
            not isinstance(operation, str)
            or operation not in {"add", "subtract", "multiply", "divide"}
            or isinstance(left, bool) or not isinstance(left, (int, float))
            or isinstance(right, bool) or not isinstance(right, (int, float))
            or not math.isfinite(left) or not math.isfinite(right)
            or set(arguments) - {"operation", "a", "b", "_invocation_id", "_trace_id"}
        ):
            raise ToolGatewayError("invalid_arguments", "calculate requires an operation and two finite numbers")
        if operation == "divide" and right == 0:
            raise ToolGatewayError("division_by_zero", "division by zero")
        if operation == "add":
            value = left + right
        elif operation == "subtract":
            value = left - right
        elif operation == "multiply":
            value = left * right
        else:
            value = left / right
        if not math.isfinite(value):
            raise ToolGatewayError("invalid_result", "calculate result is not finite")
        symbol = {"add": "+", "subtract": "-", "multiply": "×", "divide": "÷"}[operation]
        return {"success": True, "result": {"value": float(value),
                "expression": f"{left} {symbol} {right}"}, "tool": "calculate"}

    async def _get_current_time(
        self, session: AsyncSession, call: Call, arguments: Mapping[str, object],
    ) -> dict[str, object]:
        if set(arguments) - {"_invocation_id", "_trace_id"}:
            raise ToolGatewayError("invalid_arguments", "get_current_time accepts no arguments")
        now = datetime.now().astimezone()
        return {"success": True, "tool": "get_current_time", "result": {
            "datetime": now.isoformat(), "timezone": now.tzname(), "timestamp": now.timestamp(),
        }}

    async def _format_date(
        self, session: AsyncSession, call: Call, arguments: Mapping[str, object],
    ) -> dict[str, object]:
        date_string, format_name = arguments.get("date_string"), arguments.get("format")
        formats = {"short": "%m/%d/%Y", "iso": "%Y-%m-%d", "brazilian": "%d/%m/%Y"}
        if (
            not isinstance(date_string, str) or not isinstance(format_name, str)
            or format_name not in {*formats, "full"}
            or set(arguments) - {"date_string", "format", "_invocation_id", "_trace_id"}
        ):
            raise ToolGatewayError("invalid_arguments", "format_date requires an ISO date and a supported format")
        try:
            parsed = datetime.fromisoformat(date_string)
        except ValueError as exc:
            raise ToolGatewayError("invalid_arguments", "format_date requires a valid ISO date") from exc
        if format_name == "full":
            weekdays = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
            months = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
            formatted = f"{weekdays[parsed.weekday()]}, {months[parsed.month - 1]} {parsed.day}, {parsed.year}"
        else:
            formatted = parsed.strftime(formats[format_name])
        return {"success": True, "tool": "format_date", "result": {
            "date_string": date_string, "format": format_name, "formatted": formatted,
        }}

    async def _media_control_unavailable(
        self, session: AsyncSession, call: Call, arguments: Mapping[str, object],
    ) -> dict[str, object]:
        raise ToolGatewayError("tool_unavailable", "media control requires the active audio runtime")

    async def _crm_context(self, session: AsyncSession, call: Call) -> tuple[str, CrmAdapter]:
        bindings = (
            (
                await session.execute(
                    select(EstablishmentCrmBinding).where(
                        EstablishmentCrmBinding.establishment_id == call.establishment_id,
                        EstablishmentCrmBinding.is_active.is_(True),
                    )
                )
            )
            .scalars()
            .all()
        )
        if not bindings:
            raise CrmAdapterError("crm_unconfigured", "active CRM binding is not configured")
        if len(bindings) != 1:
            raise CrmAdapterError(
                "crm_binding_ambiguous", "exactly one active CRM binding is required"
            )
        adapter = self._crm_adapter or crm_adapter_from_settings()
        return bindings[0].external_account_id, adapter

    async def _request_handoff(
        self, session: AsyncSession, call: Call, arguments: Mapping[str, object]
    ) -> dict[str, object]:
        if not settings.operator_handoff_enabled:
            if call.channel == "voice_simulation":
                return {"handoff_requested": True}
            raise ToolGatewayError("operator_handoff_disabled", "operator handoff is disabled")

        reason = _optional_str(arguments.get("reason")) or "requested_by_agent"
        invocation_id = _required_str(arguments, "_invocation_id")
        idempotency_key = f"{call.id}:handoff:{invocation_id}"
        existing = await session.scalar(
            select(HandoffRequest).where(
                HandoffRequest.establishment_id == call.establishment_id,
                HandoffRequest.idempotency_key == idempotency_key,
            )
        )
        if existing is not None:
            return {
                "success": True,
                "handoff_id": existing.id,
                "handoff_requested": True,
                "idempotent_replay": True,
                "status": existing.status,
            }
        handoff = HandoffRequest(
            id=f"hof_{uuid4().hex[:12]}",
            establishment_id=call.establishment_id,
            call_id=call.id,
            idempotency_key=idempotency_key,
            status="queued",
            mode="warm_browser",
            fallback_mode="none",
            reason=reason,
            trace_id=_optional_str(arguments.get("_trace_id")) or f"tool:{invocation_id}",
            expires_at=datetime.now(UTC)
            + timedelta(seconds=settings.handoff_queue_timeout_seconds),
        )
        session.add(handoff)
        await session.flush()
        return {
            "success": True,
            "handoff_id": handoff.id,
            "handoff_requested": True,
            "reason": reason,
            "status": handoff.status,
        }

    async def _get_customer_by_phone(
        self, session: AsyncSession, call: Call, arguments: Mapping[str, object]
    ) -> dict[str, object]:
        org_id, adapter = await self._crm_context(session, call)
        phone = (
            _optional_str(arguments.get("phone_e164") or arguments.get("phone"))
            or _default_customer_phone(call)
        )
        customer = await adapter.get_customer_by_phone(org_id=org_id, phone=phone)
        return {"success": True, "customer": customer}

    async def _get_customer_by_id(
        self, session: AsyncSession, call: Call, arguments: Mapping[str, object]
    ) -> dict[str, object]:
        org_id, adapter = await self._crm_context(session, call)
        customer_id = _required_str(arguments, "customer_id")
        customer = await adapter.get_customer_by_id(org_id=org_id, customer_id=customer_id)
        return {"success": True, "customer": customer}

    async def _get_customer_facts(
        self, session: AsyncSession, call: Call, arguments: Mapping[str, object]
    ) -> dict[str, object]:
        org_id, adapter = await self._crm_context(session, call)
        customer = await self._customer_from_args(adapter, org_id, call, arguments)
        facts = await adapter.list_customer_facts(org_id=org_id, customer_id=str(customer["id"]))
        return {"success": True, "facts": facts}

    async def _get_pending_tasks(
        self, session: AsyncSession, call: Call, arguments: Mapping[str, object]
    ) -> dict[str, object]:
        org_id, adapter = await self._crm_context(session, call)
        customer = await self._customer_from_args(adapter, org_id, call, arguments)
        tasks = await adapter.list_pending_tasks(org_id=org_id, customer_id=str(customer["id"]))
        return {"success": True, "tasks": tasks}

    async def _get_call_history(
        self, session: AsyncSession, call: Call, arguments: Mapping[str, object]
    ) -> dict[str, object]:
        org_id, adapter = await self._crm_context(session, call)
        customer = await self._customer_from_args(adapter, org_id, call, arguments)
        calls = await adapter.get_call_history(org_id=org_id, customer_id=str(customer["id"]))
        return {"success": True, "calls": calls}

    async def _get_last_call(
        self, session: AsyncSession, call: Call, arguments: Mapping[str, object]
    ) -> dict[str, object]:
        history = await self._get_call_history(session, call, arguments)
        calls = cast(list[dict[str, object]], history["calls"])
        return {"success": True, "call": calls[0] if calls else None}

    async def _get_call_script(
        self, session: AsyncSession, call: Call, arguments: Mapping[str, object]
    ) -> dict[str, object]:
        org_id, adapter = await self._crm_context(session, call)
        key = _optional_str(arguments.get("key"))
        return {"success": True, "script": await adapter.get_call_script(org_id=org_id, key=key)}

    async def _get_objection_handler(
        self, session: AsyncSession, call: Call, arguments: Mapping[str, object]
    ) -> dict[str, object]:
        org_id, adapter = await self._crm_context(session, call)
        objection = _optional_str(arguments.get("objection")) or "default"
        results = await adapter.search_knowledge_base(org_id=org_id, query=objection)
        return {"success": True, "objection": objection, "handler": results[0] if results else None}

    async def _search_knowledge_base(
        self, session: AsyncSession, call: Call, arguments: Mapping[str, object]
    ) -> dict[str, object]:
        org_id, adapter = await self._crm_context(session, call)
        query = _required_str(arguments, "query")
        return {
            "success": True,
            "results": await adapter.search_knowledge_base(org_id=org_id, query=query),
        }

    async def _create_customer(
        self, session: AsyncSession, call: Call, arguments: Mapping[str, object]
    ) -> dict[str, object]:
        org_id, adapter = await self._crm_context(session, call)
        phone = _required_str(arguments, "phone_e164")
        existing = await adapter.get_customer_by_phone(org_id=org_id, phone=phone)
        if existing is not None:
            return {"success": True, "customer": existing, "created": False}
        _crm_write_started.set(True)
        customer = await adapter.create_customer(
            org_id=org_id,
            payload={
                "phone": phone,
                "name": _optional_str(arguments.get("name")),
                "email": _optional_str(arguments.get("email")),
                "status": "new",
            },
        )
        return {"success": True, "customer": customer, "created": True}

    async def _update_customer_info(
        self, session: AsyncSession, call: Call, arguments: Mapping[str, object]
    ) -> dict[str, object]:
        org_id, adapter = await self._crm_context(session, call)
        customer = await self._customer_from_args(adapter, org_id, call, arguments)
        payload: dict[str, object] = {}
        if "name" in arguments:
            payload["name"] = _optional_str(arguments.get("name"))
        if "email" in arguments:
            payload["email"] = _optional_str(arguments.get("email"))
        if "notes" in arguments:
            payload["notes"] = _optional_str(arguments.get("notes"))
        _crm_write_started.set(True)
        updated = await adapter.update_customer(
            org_id=org_id,
            customer_id=str(customer["id"]),
            payload=payload,
        )
        return {"success": True, "customer": updated}

    async def _update_customer_status(
        self, session: AsyncSession, call: Call, arguments: Mapping[str, object]
    ) -> dict[str, object]:
        org_id, adapter = await self._crm_context(session, call)
        customer = await self._customer_from_args(adapter, org_id, call, arguments)
        status = _required_str(arguments, "status")
        if status not in {
            "new",
            "contacted",
            "qualified",
            "converted",
            "not_interested",
            "invalid",
            "do_not_call",
        }:
            raise ToolGatewayError("invalid_status", "invalid customer status")
        _crm_write_started.set(True)
        updated = await adapter.update_customer(
            org_id=org_id,
            customer_id=str(customer["id"]),
            payload={"status": status},
        )
        return {"success": True, "customer": updated}

    async def _add_customer_fact(
        self, session: AsyncSession, call: Call, arguments: Mapping[str, object]
    ) -> dict[str, object]:
        org_id, adapter = await self._crm_context(session, call)
        customer = await self._customer_from_args(adapter, org_id, call, arguments)
        payload = {
            "key": _required_str(arguments, "key"),
            "value": _required_str(arguments, "value"),
            "idempotency_key": f"{call.id}:fact:{_required_str(arguments, '_invocation_id')}",
        }
        _crm_write_started.set(True)
        fact = await adapter.add_customer_fact(
            org_id=org_id,
            customer_id=str(customer["id"]),
            payload=payload,
        )
        return {"success": True, "fact": _public_crm_row(fact)}

    async def _create_task(
        self, session: AsyncSession, call: Call, arguments: Mapping[str, object]
    ) -> dict[str, object]:
        org_id, adapter = await self._crm_context(session, call)
        customer = await self._customer_from_args(adapter, org_id, call, arguments)
        payload: dict[str, object] = {
            "title": _required_str(arguments, "title"),
            "idempotency_key": f"{call.id}:task:{_required_str(arguments, '_invocation_id')}",
        }
        if due_at := _optional_str(arguments.get("due_at")):
            payload["due_at"] = due_at
        _crm_write_started.set(True)
        task = await adapter.create_task(
            org_id=org_id, customer_id=str(customer["id"]), payload=payload
        )
        return {"success": True, "task": _public_crm_row(task)}

    async def _complete_task(
        self, session: AsyncSession, call: Call, arguments: Mapping[str, object]
    ) -> dict[str, object]:
        org_id, adapter = await self._crm_context(session, call)
        task_id = _required_str(arguments, "task_id")
        _crm_write_started.set(True)
        completed = await adapter.complete_task(org_id=org_id, task_id=task_id)
        return {"success": True, "task": completed}

    async def _customer_from_args(
        self,
        adapter: CrmAdapter,
        org_id: str,
        call: Call,
        arguments: Mapping[str, object],
    ) -> dict[str, object]:
        customer_id = _optional_str(arguments.get("customer_id"))
        if customer_id:
            customer = await adapter.get_customer_by_id(org_id=org_id, customer_id=customer_id)
        else:
            phone = (
                _optional_str(arguments.get("phone_e164") or arguments.get("phone"))
                or _default_customer_phone(call)
            )
            customer = await adapter.get_customer_by_phone(org_id=org_id, phone=phone)
        if customer is None:
            raise ToolGatewayError("customer_not_found", "customer not found")
        return customer


def _tool_allowlist(tools_config: Mapping[str, object] | None) -> frozenset[str]:
    if not tools_config:
        return frozenset(DEFAULT_READ_ALLOWLIST)
    runtime = tools_config.get("runtime_tools")
    if isinstance(runtime, Mapping):
        allowlist = runtime.get("allowlist")
        writes_enabled = runtime.get("writes_enabled") is True
    else:
        allowlist = tools_config.get("allowlist")
        writes_enabled = tools_config.get("writes_enabled") is True
    if isinstance(allowlist, list):
        selected = {str(item) for item in allowlist if str(item) in REMOTE_TOOL_NAMES}
    else:
        selected = set(DEFAULT_READ_ALLOWLIST)
    if not writes_enabled:
        selected -= WRITE_TOOL_NAMES
    return frozenset(selected)


def _schema_hashes(tools_config: Mapping[str, object] | None) -> Mapping[str, object]:
    if not tools_config:
        return {}
    runtime = tools_config.get("runtime_tools")
    if isinstance(runtime, Mapping):
        hashes = runtime.get("schema_hashes")
    else:
        hashes = tools_config.get("schema_hashes")
    return hashes if isinstance(hashes, Mapping) else {}


def _tool_timeout_seconds(tool_name: str) -> float:
    if tool_name in WRITE_TOOL_NAMES:
        return float(max(0.1, settings.tool_gateway_write_timeout_seconds))
    return float(max(0.1, settings.tool_gateway_read_timeout_seconds))


def _required_str(arguments: Mapping[str, object], key: str) -> str:
    value = _optional_str(arguments.get(key))
    if value is None:
        raise ToolGatewayError("missing_argument", f"missing {key}")
    return value


def _optional_str(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _default_customer_phone(call: Call) -> str:
    phone = call.customer_phone
    if phone is not None:
        return phone
    raise ToolGatewayError(
        "customer_identifier_required",
        "customer identifier is required when call direction is unknown",
    )


def _redact_payload(value: object) -> object:
    if isinstance(value, Mapping):
        redacted: dict[str, object] = {}
        for key, item in value.items():
            key_text = str(key)
            redacted[key_text] = (
                "[redacted]" if key_text.lower() in REDACTED_KEYS else _redact_payload(item)
            )
        return redacted
    if isinstance(value, list):
        return [_redact_payload(item) for item in value]
    return value


def _public_crm_row(row: Mapping[str, object]) -> dict[str, object]:
    """Keep replay keys at the CRM boundary instead of exposing them to the model."""
    return {key: value for key, value in row.items() if key != "idempotency_key"}


tool_gateway = ToolGateway()
