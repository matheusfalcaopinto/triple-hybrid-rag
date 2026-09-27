"""
Context Management for Pipecat Voice Agent

This module handles:
- Customer context prefetch based on phone number
- Conversation history management
- Session state tracking
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from voice_agent.tools.policy import ToolRuntimeContext, build_runtime_context

if TYPE_CHECKING:
    from voice_agent.tools._crm_scope import ResolvedCrmScope

logger = logging.getLogger("voice_agent_pipecat.context")


PT_BR_LANGUAGE_POLICY = """[POLÍTICA OBRIGATÓRIA DE IDIOMA]
- Responda sempre em português brasileiro.
- Só mude para outro idioma, incluindo inglês, quando o usuário fizer um pedido explícito para
  conversar ou receber a resposta nesse idioma.
- Palavras estrangeiras, nomes de produtos, citações, termos técnicos, conteúdo de ferramentas
  ou uma transcrição ambígua não constituem um pedido explícito de mudança de idioma.
- Se houver dúvida sobre a preferência do usuário, continue em português brasileiro.
"""


def apply_voice_language_policy(prompt: str) -> str:
    """Append the stable pt-BR policy once, after all variable context."""
    if "[POLÍTICA OBRIGATÓRIA DE IDIOMA]" in prompt:
        return prompt
    return prompt + "\n\n" + PT_BR_LANGUAGE_POLICY


@dataclass
class CustomerContext:
    """Customer information from CRM prefetch."""
    
    customer_id: Optional[str] = None
    phone: str = ""
    name: str = ""
    status: str = ""
    facts: List[Dict[str, Any]] = field(default_factory=list)
    last_call_summary: Optional[str] = None
    pending_tasks: List[Dict[str, Any]] = field(default_factory=list)
    raw_data: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def is_known(self) -> bool:
        """Check if this is a known customer."""
        return self.customer_id is not None
    
    def to_context_string(self) -> str:
        """Convert to a string for LLM context injection."""
        lines = ["[CUSTOMER CONTEXT]"]
        
        if not self.is_known:
            lines.append("Customer: Unknown/New (not in CRM)")
            lines.append(f"Phone: {self.phone}")
            return "\n".join(lines)
        
        lines.append(f"Customer ID: {self.customer_id}")
        lines.append(f"Name: {self.name or 'Unknown'}")
        lines.append(f"Phone: {self.phone}")
        lines.append(f"Status: {self.status or 'Active'}")
        
        if self.facts:
            lines.append("\nKnown Facts:")
            for fact in self.facts[:5]:  # Limit to 5 facts
                fact_type = fact.get("fact_type", "")
                fact_value = fact.get("fact_value", "")
                lines.append(f"  - {fact_type}: {fact_value}")
        
        if self.last_call_summary:
            lines.append(f"\nLast Call Summary: {self.last_call_summary[:200]}")
        
        if self.pending_tasks:
            lines.append("\nPending Tasks:")
            for task in self.pending_tasks[:3]:
                lines.append(f"  - {_format_pending_task_for_prompt(task)}")
        
        return "\n".join(lines)


def _format_pending_task_for_prompt(task: Dict[str, Any]) -> str:
    """Render pending CRM tasks using the fields actually returned by task tools."""
    title = task.get("title") or task.get("description") or task.get("task_type") or "Task"
    task_type = task.get("task_type")
    due_date = task.get("due_date")
    parts = [str(title)]
    if task_type and task_type != title:
        parts.append(f"type={task_type}")
    if due_date:
        parts.append(f"due={due_date}")
    return " | ".join(parts)


@dataclass
class SessionContext:
    """Session state for a voice call."""
    
    call_sid: str = ""
    trace_id: str = ""
    caller_phone: str = ""
    customer: Optional[CustomerContext] = None
    
    # Conversation state
    messages: List[Dict[str, str]] = field(default_factory=list)
    current_topic: str = ""
    
    # Tool state
    last_tool_call: Optional[str] = None
    tool_results: List[Dict[str, Any]] = field(default_factory=list)
    
    # Timing
    call_start_time: float = 0.0
    last_activity_time: float = 0.0


async def prefetch_customer_context(
    phone: str,
    *,
    crm_scope: ResolvedCrmScope | None = None,
    tool_context: ToolRuntimeContext | None = None,
) -> CustomerContext:
    """
    Prefetch customer context from CRM based on phone number.
    
    This function calls the MCP tools server directly (not via handlers)
    to avoid FunctionCallParams signature issues during prefetch.
    
    Args:
        phone: Caller's phone number
        
    Returns:
        CustomerContext with CRM data
    """
    context = CustomerContext(phone=phone)
    
    if not phone:
        logger.warning("No phone number provided for prefetch")
        return context

    if crm_scope is None and (
        tool_context is None or getattr(tool_context, "call_test_scope", None) is None
    ):
        logger.info("CRM scope unavailable; skipping customer context prefetch")
        return context
    
    try:
        # Import MCP server directly (bypasses handler layer)
        from voice_agent.tools import get_mcp_server
        
        server = get_mcp_server()
        if tool_context is None:
            tool_context = build_runtime_context(crm_scope=crm_scope)
        
        # 1. Get customer by phone
        result = await server.call_tool_async(
            "get_customer_by_phone",
            {"phone": phone},
            tool_context,
        )
        
        if result.get("success") and result.get("result"):
            customer_data = result["result"]
            context.customer_id = customer_data.get("customer_id") or customer_data.get("id")
            context.name = customer_data.get("name", "")
            context.status = customer_data.get("status", "")
            context.raw_data = customer_data
            logger.info(
                "Prefetched customer: id=%s, name=%s",
                context.customer_id, context.name,
            )
        elif result.get("error"):
            logger.warning("Failed to get customer by phone: %s", result.get("error"))
        
        # 2. Get customer facts (if we have an ID)
        if context.customer_id:
            result = await server.call_tool_async(
                "get_customer_facts",
                {"customer_id": context.customer_id},
                tool_context,
            )
            
            if result.get("success") and result.get("result"):
                facts_data = result["result"]
                if isinstance(facts_data, list):
                    context.facts = facts_data[:10]  # Limit to 10 facts
                elif isinstance(facts_data, dict):
                    context.facts = facts_data.get("facts", [])[:10]
        
        # 3. Get last call summary
        if context.customer_id:
            result = await server.call_tool_async(
                "get_last_call",
                {"customer_id": context.customer_id},
                tool_context,
            )
            
            if result.get("success") and result.get("result"):
                call_data = result["result"]
                context.last_call_summary = call_data.get("summary", "")
        
        # 4. Get pending tasks
        if context.customer_id:
            result = await server.call_tool_async(
                "get_pending_tasks",
                {"customer_id": context.customer_id},
                tool_context,
            )
            
            if result.get("success") and result.get("result"):
                tasks_data = result["result"]
                if isinstance(tasks_data, list):
                    context.pending_tasks = tasks_data[:5]  # Limit to 5 tasks
                elif isinstance(tasks_data, dict):
                    context.pending_tasks = tasks_data.get("tasks", [])[:5]
        
    except ImportError as e:
        logger.warning("Could not import tools for prefetch: %s", e)
    except Exception as e:
        logger.exception("Error during customer prefetch: %s", e)
    
    return context


def build_system_prompt_with_context(
    base_prompt: str,
    customer_context: Optional[CustomerContext] = None,
    caller_phone: str = "",
    *,
    service_timezone: str | None = None,
) -> str:
    """
    Build the system prompt with injected customer context.
    
    Args:
        base_prompt: Base system prompt
        customer_context: Prefetched customer context
        caller_phone: Caller's phone number
        service_timezone: Configured IANA timezone for the service, not the caller's location
        
    Returns:
        Enhanced system prompt with context
    """
    parts = [base_prompt]
    
    # Add customer context if available
    if customer_context:
        parts.append("\n\n" + customer_context.to_context_string())
    elif caller_phone:
        parts.append(f"\n\n[CALLER CONTEXT]\nCaller phone: {caller_phone}")

    if service_timezone is not None:
        try:
            ZoneInfo(service_timezone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("service_timezone must be a valid IANA timezone") from exc
        parts.append(
            "\n\n[CONTEXTO OPERACIONAL DO ATENDIMENTO]\n"
            f"Fuso operacional configurado do atendimento: {service_timezone}.\n"
            "Para datas e horários sem fuso explícito no pedido, use este fuso. "
            "Se a pessoa indicar outro fuso, preserve o indicado. "
            "Este dado não informa a localização da pessoa."
        )

    # Keep the language policy last so English CRM/tool content cannot silently
    # override the voice experience chosen for this runtime.
    return apply_voice_language_policy("".join(parts))


__all__ = [
    "CustomerContext",
    "apply_voice_language_policy",
    "SessionContext",
    "prefetch_customer_context",
    "build_system_prompt_with_context",
]
