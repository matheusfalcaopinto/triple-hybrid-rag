"""Summary service - generates call summaries using LLM."""

import logging
from typing import Any, cast

from openai import AsyncOpenAI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.config import settings
from control_plane.db.models.call import CallSummary, CallTranscriptSegment
from control_plane.services.call_service import call_service

logger = logging.getLogger(__name__)


class SummaryNotReadyError(RuntimeError):
    """Raised when a call cannot be summarized yet."""


class SummaryGenerationError(RuntimeError):
    """Raised when the configured summary provider fails."""


class SummaryService:
    """Service for generating call summaries."""

    def __init__(self) -> None:
        self._client: AsyncOpenAI | None = None

    @property
    def client(self) -> AsyncOpenAI:
        """Get OpenAI client."""
        if self._client is None:
            api_key = settings.openai_api_key
            if api_key:
                self._client = AsyncOpenAI(api_key=api_key.get_secret_value())
            else:
                raise ValueError("OpenAI API key not configured")
        return self._client

    async def generate_summary(
        self,
        session: AsyncSession,
        call_id: str,
        *,
        mode: str = "openai",
    ) -> CallSummary | None:
        """Generate a summary for a completed call."""
        # Get the call
        call = await call_service.get_call(session, call_id)
        if not call:
            raise SummaryNotReadyError("call_not_found")

        # Check if summary already exists
        existing = await call_service.get_summary(session, call_id)
        if existing:
            return existing

        # Get transcript
        result = await session.execute(
            select(CallTranscriptSegment)
            .where(CallTranscriptSegment.call_id == call_id)
            .order_by(CallTranscriptSegment.started_at)
        )
        segments = list(result.scalars().all())

        if not segments:
            raise SummaryNotReadyError("transcript_unavailable")

        # Format transcript
        transcript_text = self._format_transcript(segments)

        if mode == "fake":
            summary_data = self._fake_summary(segments)
            model_used = "fake-post-call-v1"
        elif mode == "openai":
            try:
                summary_data = await self._call_llm(transcript_text)
            except Exception as exc:
                logger.error(
                    "Summary provider failed for call %s: %s",
                    call_id,
                    type(exc).__name__,
                )
                raise SummaryGenerationError(type(exc).__name__) from exc
            model_used = settings.openai_model
        else:
            raise SummaryGenerationError("unsupported_summary_mode")

        # Store summary
        summary = await call_service.add_summary(
            session,
            call_id=call_id,
            summary_text=summary_data.get("summary", ""),
            key_points=summary_data.get("key_points"),
            action_items=summary_data.get("action_items"),
            customer_intent=summary_data.get("customer_intent"),
            resolution_status=summary_data.get("resolution_status"),
            model_used=model_used,
        )

        return summary

    async def summary_exists(self, session: AsyncSession, call_id: str) -> bool:
        """Return whether a durable summary already exists."""
        return await call_service.get_summary(session, call_id) is not None

    def _format_transcript(self, segments: list[CallTranscriptSegment]) -> str:
        """Format transcript segments into text."""
        lines = []
        for seg in segments:
            speaker = seg.speaker.upper()
            lines.append(f"{speaker}: {seg.text}")
        return "\n".join(lines)

    def _fake_summary(self, segments: list[CallTranscriptSegment]) -> dict[str, Any]:
        """Produce deterministic local post-call output for E2E tests."""
        customer_segments = [seg for seg in segments if seg.speaker == "customer"]
        agent_segments = [seg for seg in segments if seg.speaker == "agent"]
        first_customer = customer_segments[0].text.strip() if customer_segments else "No customer text"
        return {
            "summary": (
                f"Deterministic fake summary for {len(segments)} transcript segments. "
                f"First customer utterance: {first_customer[:120]}"
            ),
            "key_points": [
                f"customer_segments={len(customer_segments)}",
                f"agent_segments={len(agent_segments)}",
            ],
            "action_items": [],
            "customer_intent": "fake",
            "resolution_status": "pending",
        }

    async def _call_llm(self, transcript: str) -> dict[str, Any]:
        """Call LLM to generate summary."""
        prompt = f"""Analyze the following call transcript and provide a structured summary.

Transcript:
{transcript}

Provide the response as a JSON object with the following fields:
- summary: A brief 2-3 sentence summary of the call
- key_points: List of 3-5 key points discussed
- action_items: List of any action items or follow-ups needed
- customer_intent: The main reason for the call (1-2 words)
- resolution_status: One of "resolved", "pending", "escalated", "unresolved"

JSON response:"""

        response = await self.client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a call analysis assistant. Provide structured summaries of customer calls.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=500,
            response_format={"type": "json_object"},
        )

        import json

        content = response.choices[0].message.content or "{}"
        return cast(dict[str, Any], json.loads(content))


# Singleton instance
summary_service: SummaryService = SummaryService()
