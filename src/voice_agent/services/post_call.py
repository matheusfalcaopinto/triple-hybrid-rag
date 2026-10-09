"""
Post-Call Processing Service

Handles automatic post-call actions:
- Save call summary to CRM
- Update call transcript
- Detect outcome and sentiment
- Generate AI-powered summaries
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from ..config import SETTINGS
from ..tools._execution import ToolExecutionSession
from ..tools.policy import ToolRuntimeContext, build_runtime_context, is_authorized

if TYPE_CHECKING:
    from voice_agent.call_validation.scope import CallTestScope
    from voice_agent.tools._crm_scope import ResolvedCrmScope

logger = logging.getLogger("voice_agent.services.post_call")

INTERNAL_POST_CALL_TOOL_ALLOWLIST = frozenset(
    {
        "get_customer_by_phone",
        "save_call_summary",
        "update_call_transcript",
    }
)


def build_internal_post_call_tool_context(
    *,
    crm_scope: ResolvedCrmScope | None = None,
    execution_session: ToolExecutionSession | None = None,
    call_test_scope: CallTestScope | None = None,
) -> ToolRuntimeContext:
    """Authorize only the tool calls required for runtime-owned post-call persistence."""
    authority = execution_session.authority if execution_session is not None else None
    tenant_id = authority.tenant_id if authority is not None else None
    agent_id = authority.agent_id if authority is not None else None
    env_context = build_runtime_context(
        tenant_id=tenant_id,
        agent_id=agent_id,
        environment="production",
    )
    suite_fields = (
        {"call_test_scope": call_test_scope, "operation_origin": "post_call"}
        if call_test_scope is not None else {}
    )
    return ToolRuntimeContext(
        tenant_id=tenant_id,
        agent_id=agent_id,
        crm_scope=crm_scope,
        execution_session=execution_session,
        allowlist=INTERNAL_POST_CALL_TOOL_ALLOWLIST,
        denylist=env_context.denylist,
        environment="production",
        **suite_fields,
    )


@dataclass
class PostCallData:
    """Data collected for post-call processing."""
    
    call_sid: str
    caller_phone: str
    customer_id: str | None = None
    duration_seconds: float = 0.0
    messages: list[dict[str, str]] = field(default_factory=list)
    transcript: str = ""


class PostCallStatus(str, Enum):
    SKIPPED = "skipped"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    PARTIAL = "partial"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True, slots=True)
class PostCallPhaseOutcome:
    status: str
    attempt_id: str | None = None
    operation_status: str | None = None
    effect_status: str | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class PostCallOutcome:
    status: PostCallStatus
    call_id: str | None = None
    summary: PostCallPhaseOutcome | None = None
    transcript: PostCallPhaseOutcome | None = None
    reason: str | None = None


POST_CALL_SUMMARY_INVOCATION_ID = "post_call:summary"
POST_CALL_TRANSCRIPT_INVOCATION_ID = "post_call:transcript"
POST_CALL_SOURCE_MODULE = "voice_agent.tools.crm_calls"


def extract_transcript_from_messages(messages: list[dict[str, str]]) -> str:
    """
    Extract readable transcript from LLM context messages.
    
    Args:
        messages: List of conversation messages from LLM context
        
    Returns:
        Human-readable transcript string
    """
    lines = []
    
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        
        # Skip system messages and empty content
        if role == "system" or not content:
            continue
        
        # Skip tool calls and results
        if role in ("tool", "function"):
            continue
            
        # Format based on role
        if role == "user":
            lines.append(f"Cliente: {content}")
        elif role == "assistant":
            lines.append(f"Agente: {content}")
    
    return "\n".join(lines)


async def generate_ai_summary(transcript: str) -> str:
    """
    Generate concise summary from transcript using LLM.
    
    Args:
        transcript: Full conversation transcript
        
    Returns:
        Concise summary (1-3 sentences)
    """
    if not transcript or len(transcript) < 50:
        return "Chamada breve - sem conteúdo significativo"
    
    if not SETTINGS.use_ai_summary_generation:
        # Simple truncation fallback
        return transcript[:200] + "..." if len(transcript) > 200 else transcript
    
    try:
        from openai import AsyncOpenAI
        
        client = AsyncOpenAI(
            base_url=SETTINGS.openai_base_url,
            api_key=SETTINGS.openai_api_key,
        )
        
        response = await client.chat.completions.create(
            model=SETTINGS.openai_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Resuma esta conversa telefônica em 1-2 frases em português. "
                        "Foque em: necessidades do cliente, informações fornecidas, "
                        "próximos passos. "
                        "Seja conciso e objetivo."
                    )
                },
                {
                    "role": "user",
                    "content": transcript
                }
            ],
            max_tokens=150,
            temperature=0.3,
        )
        
        content = response.choices[0].message.content
        return content.strip() if content else ""
        
    except Exception as e:
        logger.error("Failed to generate AI summary: %s", e)
        # Fallback to simple truncation
        return transcript[:200] + "..." if len(transcript) > 200 else transcript


def analyze_conversation_outcome(transcript: str) -> tuple[str, str]:
    """
    Analyze conversation to determine outcome and sentiment.
    
    Args:
        transcript: Full conversation transcript
        
    Returns:
        Tuple of (outcome, sentiment)
        - outcome: interested, not_interested, callback, demo_scheduled, issue_resolved, completed
        - sentiment: positive, neutral, negative
    """
    transcript_lower = transcript.lower()
    
    # Detect outcome - Portuguese and English keywords
    if any(word in transcript_lower for word in [
        "interessado", "interested", "sounds good", "parece bom",
        "vamos fazer", "let's do it", "quero", "i want",
        "me inscreva", "sign me up", "fechado", "agreed"
    ]):
        outcome = "interested"
    elif any(word in transcript_lower for word in [
        "não interessado", "not interested", "não obrigado", "no thank you",
        "não agora", "not now", "sem interesse", "no interest"
    ]):
        outcome = "not_interested"
    elif any(word in transcript_lower for word in [
        "ligar depois", "call back", "retornar", "follow up",
        "semana que vem", "next week", "outro dia", "another day",
        "me liga", "call me"
    ]):
        outcome = "callback"
    elif any(word in transcript_lower for word in [
        "agendar", "schedule", "marcar", "book", "appointment",
        "reunião", "meeting", "demo", "demonstração"
    ]):
        outcome = "demo_scheduled"
    elif any(word in transcript_lower for word in [
        "resolvido", "resolved", "solucionado", "solved",
        "ajudou", "helped", "funcionou", "worked",
        "consertado", "fixed"
    ]):
        outcome = "issue_resolved"
    else:
        outcome = "completed"
    
    # Detect sentiment - Portuguese and English keywords
    positive_words = [
        "obrigado", "thank you", "thanks", "ótimo", "great",
        "excelente", "excellent", "perfeito", "perfect",
        "maravilhoso", "wonderful", "ajudou muito", "very helpful",
        "agradeço", "appreciate", "bom", "good"
    ]
    negative_words = [
        "frustrado", "frustrated", "decepcionado", "disappointed",
        "irritado", "angry", "infeliz", "unhappy", "péssimo", "terrible",
        "horrível", "horrible", "ruim", "bad", "problema", "problem"
    ]
    
    positive_count = sum(1 for word in positive_words if word in transcript_lower)
    negative_count = sum(1 for word in negative_words if word in transcript_lower)
    
    if positive_count > negative_count + 1:
        sentiment = "positive"
    elif negative_count > positive_count:
        sentiment = "negative"
    else:
        sentiment = "neutral"
    
    logger.debug(
        "Conversation analysis: outcome=%s, sentiment=%s (pos=%d, neg=%d)",
        outcome, sentiment, positive_count, negative_count
    )
    
    return outcome, sentiment


async def process_post_call(
    call_sid: str,
    caller_phone: str,
    duration: float,
    messages: list[dict[str, str]],
    customer_id: str | None = None,
    call_type: str = "inbound_support",
    *,
    crm_scope: ResolvedCrmScope | None = None,
    execution_session: ToolExecutionSession | None = None,
    call_test_scope: CallTestScope | None = None,
) -> PostCallOutcome:
    """
    Process post-call data and save to CRM.
    
    This is the main entry point for post-call processing.
    It extracts the transcript, generates a summary, analyzes
    outcome/sentiment, and saves everything to the database.
    
    Args:
        call_sid: Unique call identifier
        caller_phone: Caller's phone number
        duration: Call duration in seconds
        messages: List of conversation messages from LLM context
        customer_id: Known customer ID (if prefetched)
        call_type: Trusted runtime call classification to persist
        
    Returns:
        Structured post-call outcome without transcript or prompt payloads.
    """
    if not SETTINGS.auto_save_call_summary:
        logger.debug("Auto-save call summary disabled, skipping post-call processing")
        return PostCallOutcome(status=PostCallStatus.SKIPPED, reason="auto_save_disabled")
    
    if duration < SETTINGS.min_call_duration_to_save:
        logger.info(
            "Call too short to save: %.1fs < %.1fs minimum",
            duration, SETTINGS.min_call_duration_to_save
        )
        return PostCallOutcome(status=PostCallStatus.SKIPPED, reason="call_too_short")
    
    logger.info(
        "Starting post-call processing for call_sid=%s, duration=%.1fs",
        call_sid, duration
    )

    if crm_scope is None and call_test_scope is None:
        logger.info("CRM scope unavailable; skipping post-call CRM persistence")
        return PostCallOutcome(status=PostCallStatus.SKIPPED, reason="crm_scope_unavailable")

    if execution_session is None:
        logger.warning("Execution session unavailable; skipping post-call CRM persistence")
        return PostCallOutcome(
            status=PostCallStatus.FAILED,
            summary=PostCallPhaseOutcome(
                status="failed",
                error="tool_execution_context_required",
                effect_status="not_started",
            ),
            reason="tool_execution_context_required",
        )
    
    try:
        from voice_agent.tools import get_mcp_server
        
        server = get_mcp_server()
        tool_context = build_internal_post_call_tool_context(
            crm_scope=crm_scope,
            execution_session=execution_session,
            **({"call_test_scope": call_test_scope} if call_test_scope is not None else {}),
        )
        if not execution_session.validate_context(tool_context):
            logger.warning("Post-call execution authority rejected for call_sid=%s", call_sid)
            return PostCallOutcome(
                status=PostCallStatus.FAILED,
                reason="tool_execution_authority_mismatch",
            )
        
        # Get or find customer ID
        if not customer_id and caller_phone:
            result = await server.call_tool_async(
                "get_customer_by_phone",
                {"phone": caller_phone},
                tool_context,
            )
            if result.get("success") is False:
                logger.warning("Post-call customer lookup failed for call_sid=%s", call_sid)
                return PostCallOutcome(
                    status=PostCallStatus.FAILED,
                    reason="customer_lookup_failed",
                )
            if result.get("success") and result.get("result"):
                customer_data: Any = result["result"]
                if isinstance(customer_data, dict):
                    customer_id = customer_data.get("customer_id") or customer_data.get("id")
                logger.info("Found customer ID for post-call: %s", customer_id)
        
        if not customer_id:
            logger.warning(
                "No customer ID for post-call save, caller=%s",
                caller_phone[:6] + "****" if len(caller_phone) > 6 else caller_phone
            )
            # We could create a customer here, but for now we'll skip
            return PostCallOutcome(status=PostCallStatus.SKIPPED, reason="customer_not_found")
        
        # Extract transcript from messages
        transcript = extract_transcript_from_messages(messages)
        
        if not transcript:
            logger.info("No transcript to save for call_sid=%s", call_sid)
            return PostCallOutcome(status=PostCallStatus.SKIPPED, reason="empty_transcript")
        
        logger.debug("Extracted transcript: %d characters", len(transcript))

        summary_cached_result = _authorized_cached_phase_result(
            server,
            tool_context,
            execution_session,
            invocation_id=POST_CALL_SUMMARY_INVOCATION_ID,
            tool_name="save_call_summary",
        )
        if summary_cached_result is not None:
            logger.info("Replaying post-call summary phase for call_sid=%s", call_sid)
            result = summary_cached_result
        else:
            if call_test_scope is not None and execution_session.snapshot().mutation_fenced:
                # The same owned session must retain its uncertainty barrier. A
                # summary generation cannot establish whether an earlier write happened.
                return PostCallOutcome(
                    status=PostCallStatus.UNCERTAIN,
                    summary=PostCallPhaseOutcome(
                        status="blocked",
                        error="tool_execution_reconciliation_required",
                        effect_status="not_started",
                    ),
                    reason="tool_execution_reconciliation_required",
                )
            # Generate AI summary only if the summary phase has not already settled.
            summary = await generate_ai_summary(transcript)
            logger.debug("Generated summary length: %d", len(summary))

            # Analyze outcome and sentiment
            outcome, sentiment = analyze_conversation_outcome(transcript)

            # Save call summary
            result = await server.call_tool_async(
                "save_call_summary",
                {
                    "customer_id": customer_id,
                    "summary": summary,
                    "outcome": outcome,
                    "call_type": call_type,
                    "duration_seconds": int(duration),
                    "sentiment": sentiment,
                },
                tool_context,
                invocation_id=POST_CALL_SUMMARY_INVOCATION_ID,
            )
        
        if result.get("success"):
            call_result: Any = result.get("result", {})
            call_id = call_result.get("call_id") if isinstance(call_result, dict) else None
            logger.info(
                "Post-call summary saved: call_id=%s",
                call_id,
            )
            
            summary_outcome = _phase_outcome(
                "succeeded",
                result,
                execution_session=execution_session,
                invocation_id=POST_CALL_SUMMARY_INVOCATION_ID,
                tool_name="save_call_summary",
            )

            if not _usable_call_id(call_id):
                return PostCallOutcome(
                    status=PostCallStatus.PARTIAL,
                    summary=summary_outcome,
                    transcript=PostCallPhaseOutcome(
                        status="failed",
                        effect_status="not_started",
                        error="missing_call_id",
                    ),
                    reason="missing_call_id",
                )

            # Update transcript if we have a call_id
            if call_id and transcript:
                transcript_result = await server.call_tool_async(
                    "update_call_transcript",
                    {"call_id": call_id, "transcript": transcript},
                    tool_context,
                    invocation_id=POST_CALL_TRANSCRIPT_INVOCATION_ID,
                )
                if transcript_result.get("success"):
                    logger.info("Transcript saved for call_id=%s", call_id)
                    return PostCallOutcome(
                        status=PostCallStatus.SUCCEEDED,
                        call_id=str(call_id),
                        summary=summary_outcome,
                        transcript=_phase_outcome(
                            "succeeded",
                            transcript_result,
                            execution_session=execution_session,
                            invocation_id=POST_CALL_TRANSCRIPT_INVOCATION_ID,
                            tool_name="update_call_transcript",
                        ),
                    )
                if transcript_result.get("uncertain"):
                    logger.warning("Transcript save uncertain for call_id=%s", call_id)
                    return PostCallOutcome(
                        status=PostCallStatus.UNCERTAIN,
                        call_id=str(call_id),
                        summary=summary_outcome,
                        transcript=_phase_outcome("uncertain", transcript_result),
                    )
                if transcript_result.get("effect_status") == "not_started":
                    return PostCallOutcome(
                        status=PostCallStatus.PARTIAL,
                        call_id=str(call_id),
                        summary=summary_outcome,
                        transcript=_phase_outcome("failed", transcript_result),
                    )
                else:
                    logger.warning(
                        "Failed to save transcript: %s",
                        transcript_result.get("error")
                    )
                    return PostCallOutcome(
                        status=PostCallStatus.UNCERTAIN,
                        call_id=str(call_id),
                        summary=summary_outcome,
                        transcript=_phase_outcome("uncertain", transcript_result),
                    )
            
            return PostCallOutcome(
                status=PostCallStatus.SUCCEEDED,
                call_id=str(call_id) if call_id is not None else None,
                summary=summary_outcome,
            )
        if result.get("uncertain"):
            logger.warning("Post-call summary save uncertain for call_sid=%s", call_sid)
            return PostCallOutcome(
                status=PostCallStatus.UNCERTAIN,
                summary=_phase_outcome("uncertain", result),
            )
        else:
            logger.error("Failed to save call summary: %s", result.get("error"))
            return PostCallOutcome(
                status=PostCallStatus.FAILED,
                summary=_phase_outcome("failed", result),
                reason=str(result.get("error") or "summary_failed"),
            )
            
    except ImportError as e:
        logger.warning("Could not import tools for post-call: %s", e)
        return PostCallOutcome(status=PostCallStatus.FAILED, reason="tool_import_failed")
    except asyncio.CancelledError:
        logger.info("Post-call processing cancelled for call_sid=%s", call_sid)
        raise
    except Exception as e:
        logger.exception("Error in post-call processing: %s", e)
        return PostCallOutcome(status=PostCallStatus.FAILED, reason="post_call_exception")

def _phase_outcome(
    status: str,
    result: dict[str, Any],
    *,
    execution_session: ToolExecutionSession | None = None,
    invocation_id: str | None = None,
    tool_name: str | None = None,
) -> PostCallPhaseOutcome:
    snapshot = None
    if execution_session is not None and invocation_id is not None and tool_name is not None:
        snapshot = execution_session.get_attempt(
            invocation_id,
            POST_CALL_SOURCE_MODULE,
            tool_name,
        )
    return PostCallPhaseOutcome(
        status=status,
        attempt_id=result.get("attempt_id") or (snapshot.attempt_id if snapshot else None),
        operation_status=result.get("operation_status")
        or (snapshot.operation_status if snapshot else None),
        effect_status=result.get("effect_status") or (snapshot.effect_status if snapshot else None),
        error=result.get("error"),
    )


def _authorized_cached_phase_result(
    server: Any,
    context: ToolRuntimeContext,
    execution_session: ToolExecutionSession,
    *,
    invocation_id: str,
    tool_name: str,
) -> dict[str, Any] | None:
    if execution_session.is_closed or not execution_session.validate_context(context):
        return None
    tool = getattr(server, "tools", {}).get(tool_name)
    if not tool:
        return None
    metadata = tool.get("metadata")
    if metadata is None or not is_authorized(metadata, context):
        return None
    cached = execution_session.get_result(invocation_id, POST_CALL_SOURCE_MODULE, tool_name)
    if cached is not None:
        return cached
    attempt = execution_session.get_attempt(invocation_id, POST_CALL_SOURCE_MODULE, tool_name)
    if attempt is not None and attempt.operation_status == "pending":
        return {
            "success": False,
            "error": "tool_execution_pending",
            "attempt_id": attempt.attempt_id,
            "operation_status": attempt.operation_status,
            "effect_status": attempt.effect_status,
            "uncertain": True,
            "retryable": False,
        }
    return None


def _usable_call_id(value: Any) -> bool:
    if value is None:
        return False
    text = str(value).strip()
    return bool(text) and text.lower() != "none"


# Singleton pattern
_post_call_service: PostCallService | None = None


class PostCallService:
    """Service for managing post-call processing."""
    
    def __init__(self) -> None:
        logger.info("Post-call processing service initialized")
    
    async def process(
        self,
        call_sid: str,
        caller_phone: str,
        duration: float,
        messages: list[dict[str, str]],
        customer_id: str | None = None,
        call_type: str = "inbound_support",
        *,
        crm_scope: ResolvedCrmScope | None = None,
        execution_session: ToolExecutionSession | None = None,
    ) -> PostCallOutcome:
        """Process post-call data."""
        return await process_post_call(
            call_sid=call_sid,
            caller_phone=caller_phone,
            duration=duration,
            messages=messages,
            customer_id=customer_id,
            call_type=call_type,
            crm_scope=crm_scope,
            execution_session=execution_session,
        )


def get_post_call_service() -> PostCallService:
    """Get or create the post-call service singleton."""
    global _post_call_service
    if _post_call_service is None:
        _post_call_service = PostCallService()
    return _post_call_service
