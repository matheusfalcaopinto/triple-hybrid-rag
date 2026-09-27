"""Tool exposure policy for the voice runtime."""

from __future__ import annotations

import copy
import logging
import os
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Iterable, Mapping

if TYPE_CHECKING:
    from voice_agent.tools._crm_scope import ResolvedCrmScope
    from voice_agent.tools._execution import ToolExecutionSession

logger = logging.getLogger("voice_agent.tools.policy")


class ToolTier(str, Enum):
    PRODUCTION = "production"
    CANDIDATE = "candidate"
    MOCK = "mock"
    DISABLED = "disabled"


@dataclass(frozen=True, slots=True)
class ToolRuntimeContext:
    tenant_id: str | None = None
    agent_id: str | None = None
    crm_scope: ResolvedCrmScope | None = None
    call_test_scope: Any | None = None
    execution_session: ToolExecutionSession | None = None
    allowlist: frozenset[str] | None = None
    denylist: frozenset[str] = field(default_factory=frozenset)
    environment: str | None = None
    operation_origin: str = "llm"


@dataclass(frozen=True, slots=True)
class ToolMetadata:
    name: str
    tier: ToolTier
    source_module: str
    active_backend: str | None = None
    reason: str = ""


SENSITIVE_KEYS = {
    "api_key",
    "apikey",
    "auth_token",
    "authorization",
    "bcc",
    "body",
    "content",
    "email",
    "from",
    "from_",
    "message",
    "password",
    "phone",
    "secret",
    "subject",
    "to",
    "token",
}

PRODUCTION_TOOLS = {
    "get_current_time",
    "calculate",
    "format_date",
    "end_call",
    "wait_for_user",
    "get_customer_by_phone",
    "get_customer_by_id",
    "search_customers",
    "get_customer_facts",
    "get_facts_by_type",
    "search_customers_by_fact",
    "get_call_history",
    "get_last_call",
    "get_calls_by_outcome",
    "get_pending_tasks",
    "get_all_pending_tasks",
    "get_overdue_tasks",
    "search_knowledge_base",
    "get_knowledge_by_category",
    "get_knowledge_by_id",
    "list_categories",
    "get_call_script",
    "get_all_call_scripts",
    "get_objection_handler",
    "list_objections",
}

CANDIDATE_TOOLS = {
    "create_customer",
    "update_customer_status",
    "update_customer_info",
    "add_customer_fact",
    "save_call_summary",
    "update_call_transcript",
    "create_task",
    "complete_task",
    "update_task",
    "delete_customer_fact",
    "delete_task",
    "add_knowledge_item",
    "update_knowledge_item",
    "delete_knowledge_item",
    "create_calendar_event",
    "list_upcoming_calendar_events",
    "search_calendar_events",
    "get_calendar_event",
    "update_calendar_event",
    "cancel_calendar_event",
    "check_calendar_availability",
    "list_calendar_attendees",
    "get_calendar_availability_for_attendee",
    "book_appointment",
    "get_communication_status",
    "send_email",
    "send_html_email",
    "send_bulk_email",
    "send_email_template",
    "send_whatsapp_message",
    "send_whatsapp_image",
    "send_whatsapp_video",
    "send_whatsapp_document",
    "send_whatsapp_audio",
    "send_whatsapp_generated_audio",
    "send_whatsapp_location",
    "send_whatsapp_template",
}

MOCK_TOOLS = {"get_weather"}
DISABLED_TOOLS = {"get_system_info"}


def classify_tool(name: str, source_module: str) -> ToolMetadata:
    """Classify a tool into its runtime governance tier."""

    if source_module == "voice_agent.tools.whatsapp_evolution":
        return ToolMetadata(
            name=name,
            tier=ToolTier.DISABLED,
            source_module=source_module,
            active_backend="evolution",
            reason=(
                "Standalone Evolution registry is disabled; voice_agent.tools.whatsapp "
                "owns the active WhatsApp backend."
            ),
        )

    if name in DISABLED_TOOLS:
        tier = ToolTier.DISABLED
    elif name in MOCK_TOOLS:
        tier = ToolTier.MOCK
    elif name in CANDIDATE_TOOLS:
        tier = ToolTier.CANDIDATE
    elif name in PRODUCTION_TOOLS:
        tier = ToolTier.PRODUCTION
    else:
        tier = ToolTier.CANDIDATE

    active_backend = None
    if source_module == "voice_agent.tools.whatsapp":
        active_backend = os.getenv("WHATSAPP_BACKEND", "evolution").strip().lower() or "evolution"

    return ToolMetadata(
        name=name,
        tier=tier,
        source_module=source_module,
        active_backend=active_backend,
        reason=f"{name} classified as {tier.value}",
    )


def build_runtime_context(
    *,
    tenant_id: str | None = None,
    agent_id: str | None = None,
    crm_scope: ResolvedCrmScope | None = None,
    call_test_scope: Any | None = None,
    execution_session: ToolExecutionSession | None = None,
    allowlist: Iterable[str] | None = None,
    denylist: Iterable[str] | None = None,
    environment: str | None = None,
    operation_origin: str = "llm",
) -> ToolRuntimeContext:
    """Build policy context from explicit arguments plus environment overrides."""
    if crm_scope is not None and call_test_scope is not None:
        raise ValueError("crm_scope and call_test_scope are mutually exclusive")

    env_allowlist = _csv_env("VOICE_AGENT_TOOL_ALLOWLIST")
    env_denylist = _csv_env("VOICE_AGENT_TOOL_DENYLIST")

    if tenant_id:
        env_allowlist |= _csv_env(f"VOICE_AGENT_TOOL_ALLOWLIST_TENANT_{_env_suffix(tenant_id)}")
        env_denylist |= _csv_env(f"VOICE_AGENT_TOOL_DENYLIST_TENANT_{_env_suffix(tenant_id)}")

    if agent_id:
        env_allowlist |= _csv_env(f"VOICE_AGENT_TOOL_ALLOWLIST_AGENT_{_env_suffix(agent_id)}")
        env_denylist |= _csv_env(f"VOICE_AGENT_TOOL_DENYLIST_AGENT_{_env_suffix(agent_id)}")

    explicit_allowlist = set(allowlist or ())
    explicit_denylist = set(denylist or ())
    combined_allowlist = env_allowlist | explicit_allowlist

    return ToolRuntimeContext(
        tenant_id=tenant_id,
        agent_id=agent_id,
        crm_scope=crm_scope,
        call_test_scope=call_test_scope,
        execution_session=execution_session,
        allowlist=frozenset(combined_allowlist) if combined_allowlist else None,
        denylist=frozenset(env_denylist | explicit_denylist),
        environment=(
            environment
            or os.getenv("VOICE_AGENT_TOOL_ENV")
            or os.getenv("APP_ENV")
            or os.getenv("ENVIRONMENT")
            or "production"
        ).strip().lower(),
        operation_origin=(operation_origin or "llm").strip().lower() or "llm",
    )


def is_authorized(metadata: ToolMetadata, context: ToolRuntimeContext | None = None) -> bool:
    """Return whether a tool may be exposed or executed in the given context."""

    context = context or build_runtime_context()

    if metadata.name in context.denylist:
        return False
    if metadata.tier == ToolTier.DISABLED:
        return False
    if context.call_test_scope is not None:
        # Synthetic destinations have an explicit, bounded capability contract.
        # Candidate business handlers remain disabled outside this private scope.
        from voice_agent.call_validation.manifest import CAPABILITIES

        if context.crm_scope is not None:
            return False
        spec = CAPABILITIES.get(metadata.name)
        if spec is None or context.operation_origin not in spec.get("origins", ()):
            return False
        return context.allowlist is None or metadata.name in context.allowlist
    allowed_tiers = _allowed_tiers(context.environment or "production")
    if metadata.tier == ToolTier.MOCK and metadata.tier not in allowed_tiers:
        return False
    if context.allowlist is not None:
        return metadata.name in context.allowlist

    return metadata.tier in allowed_tiers


def redact_payload(value: Any) -> Any:
    """Return a redacted copy suitable for audit logs."""

    if isinstance(value, Mapping):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            if _is_sensitive_key(str(key)):
                redacted[str(key)] = "[REDACTED]"
            else:
                redacted[str(key)] = redact_payload(item)
        return redacted
    if isinstance(value, list):
        return [redact_payload(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_payload(item) for item in value)
    return value


def validate_tool_result(result: Any) -> dict[str, Any]:
    """Normalize tool output so unauthorized success is not fabricated by the wrapper."""

    if result is None:
        return {"success": False, "error": "Tool returned no result"}
    if isinstance(result, dict):
        normalized = copy.deepcopy(result)
        if "error" in normalized and "success" not in normalized:
            normalized["success"] = False
        return normalized
    if isinstance(result, (str, int, float, bool)):
        return {"value": result}
    if isinstance(result, list):
        return {"items": result}
    return {"success": False, "error": f"Unsupported tool result type: {type(result).__name__}"}


class ToolRateLimiter:
    """Small in-memory per-process rate limiter for tool calls."""

    def __init__(self, limit_per_minute: int | None = None) -> None:
        self.limit_per_minute = limit_per_minute or int(
            os.getenv("VOICE_AGENT_TOOL_RATE_LIMIT_PER_MINUTE", "60")
        )
        self._calls: dict[str, list[float]] = {}

    def allow(self, key: str) -> bool:
        if self.limit_per_minute <= 0:
            return True
        now = time.monotonic()
        window_start = now - 60.0
        calls = [ts for ts in self._calls.get(key, []) if ts >= window_start]
        if len(calls) >= self.limit_per_minute:
            self._calls[key] = calls
            return False
        calls.append(now)
        self._calls[key] = calls
        return True


def audit_tool_event(
    action: str,
    metadata: ToolMetadata,
    *,
    arguments: Mapping[str, Any] | None = None,
    result: Any = None,
    context: ToolRuntimeContext | None = None,
    duration_ms: float | None = None,
) -> None:
    """Emit redacted structured audit logs for tool policy and execution decisions."""

    payload = {
        "action": action,
        "tool": metadata.name,
        "tier": metadata.tier.value,
        "source_module": metadata.source_module,
        "active_backend": metadata.active_backend,
        "tenant_id": context.tenant_id if context else None,
        "agent_id": context.agent_id if context else None,
        "arguments": redact_payload(dict(arguments or {})),
        "result": redact_payload(result) if result is not None else None,
        "duration_ms": round(duration_ms, 2) if duration_ms is not None else None,
    }
    logger.info("tool_audit %s", payload)


def _allowed_tiers(environment: str) -> set[ToolTier]:
    configured = _csv_env("VOICE_AGENT_TOOL_TIERS")
    if configured:
        return {ToolTier(value) for value in configured if value in ToolTier._value2member_map_}

    if environment in {"dev", "development", "test", "testing", "local"}:
        return {ToolTier.PRODUCTION, ToolTier.CANDIDATE, ToolTier.MOCK}
    if environment in {"staging", "stage"}:
        return {ToolTier.PRODUCTION, ToolTier.CANDIDATE}
    return {ToolTier.PRODUCTION}


def _csv_env(name: str) -> set[str]:
    raw = os.getenv(name, "")
    return {item.strip() for item in raw.split(",") if item.strip()}


def _env_suffix(value: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", value.upper()).strip("_")


def _is_sensitive_key(key: str) -> bool:
    normalized = key.lower().strip()
    return normalized in SENSITIVE_KEYS or any(token in normalized for token in SENSITIVE_KEYS)
