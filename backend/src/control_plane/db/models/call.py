"""Call and artifact models."""

from datetime import datetime
from typing import Any

from sqlalchemy import (
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from control_plane.db.models.base import JSONB, Base, TimestampMixin


class Call(Base, TimestampMixin):
    """Call model."""

    __tablename__ = "calls"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    establishment_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("establishments.id", ondelete="CASCADE"), nullable=False, index=True
    )
    agent_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("agents.id", ondelete="SET NULL"), nullable=True, index=True
    )
    agent_version_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("agent_versions.id", ondelete="SET NULL"), nullable=True
    )
    runtime_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("runtimes.id", ondelete="SET NULL"), nullable=True
    )

    # Provider info
    product_call_id: Mapped[str | None] = mapped_column(
        String(36), unique=True, nullable=True, index=True
    )
    engine_call_id: Mapped[str | None] = mapped_column(
        String(36), unique=True, nullable=True, index=True
    )
    provider: Mapped[str] = mapped_column(
        Enum("twilio", "meta", "fake", name="call_provider"),
        nullable=False,
        default="twilio",
    )
    channel: Mapped[str] = mapped_column(String(32), nullable=False, default="pstn", index=True)
    provider_call_sid: Mapped[str | None] = mapped_column(
        String(100), unique=True, nullable=True, index=True
    )
    outbound_idempotency_key: Mapped[str | None] = mapped_column(
        String(255), nullable=True, index=True
    )
    outbound_request_fingerprint: Mapped[str | None] = mapped_column(
        String(64), nullable=True
    )
    outbound_dispatch_status: Mapped[str | None] = mapped_column(
        String(32), nullable=True, index=True
    )
    outbound_dispatch_error: Mapped[str | None] = mapped_column(String(255), nullable=True)
    outbound_dispatched_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    # Call direction and parties
    direction: Mapped[str] = mapped_column(
        Enum("inbound", "outbound", name="call_direction"),
        nullable=False,
    )
    from_e164: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    to_e164: Mapped[str] = mapped_column(String(20), nullable=False, index=True)

    # Status
    status: Mapped[str] = mapped_column(
        Enum(
            "queued",
            "ringing",
            "in_progress",
            "completed",
            "busy",
            "failed",
            "no_answer",
            "cancelled",
            "handoff",
            name="call_status",
        ),
        nullable=False,
        default="queued",
    )

    # Timestamps
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    answered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Hangup info
    hangup_by: Mapped[str | None] = mapped_column(String(50), nullable=True)
    final_status: Mapped[str | None] = mapped_column(String(50), nullable=True)
    projected_sequence: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # Sentiment (computed async)
    sentiment_label: Mapped[str | None] = mapped_column(String(20), nullable=True)
    sentiment_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    sentiment_computed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    transcript_status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    recording_status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    post_call_status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")

    # Campaign reference (if part of a campaign)
    campaign_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("campaigns.id", ondelete="SET NULL"), nullable=True
    )
    lead_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("leads.id", ondelete="SET NULL"), nullable=True
    )

    __table_args__ = (
        UniqueConstraint(
            "establishment_id",
            "outbound_idempotency_key",
            name="uq_calls_establishment_outbound_idempotency_key",
        ),
    )

    @property
    def customer_phone(self) -> str | None:
        """Customer endpoint from persisted direction, absent when direction is unknown."""
        if self.direction == "inbound":
            return self.from_e164
        if self.direction == "outbound":
            return self.to_e164
        return None


class CallEvent(Base):
    """Call lifecycle events."""

    __tablename__ = "call_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    call_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("calls.id", ondelete="CASCADE"), nullable=False, index=True
    )
    event_type: Mapped[str] = mapped_column(String(50), nullable=False)
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    idempotency_key: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    payload: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class CallEngineEventInbox(Base):
    """Raw call-engine event inbox used for idempotent projection/replay."""

    __tablename__ = "call_engine_event_inbox"

    event_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    call_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("calls.id", ondelete="CASCADE"), nullable=True, index=True
    )
    product_call_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    engine_call_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    provider_call_sid: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    tenant_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    trace_id: Mapped[str] = mapped_column(String(128), nullable=False)
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    raw_event: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    projection_status: Mapped[str] = mapped_column(String(32), nullable=False, default="stored")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        UniqueConstraint(
            "engine_call_id",
            "sequence",
            name="uq_call_engine_event_inbox_engine_call_id_sequence",
        ),
    )


class CallTranscriptSegment(Base):
    """Transcript segment for a call."""

    __tablename__ = "call_transcript_segments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    call_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("calls.id", ondelete="CASCADE"), nullable=False, index=True
    )
    segment_id: Mapped[str] = mapped_column(String(100), nullable=False)
    speaker: Mapped[str] = mapped_column(
        Enum("customer", "agent", "system", name="speaker_type"),
        nullable=False,
    )
    text: Mapped[str] = mapped_column(Text, nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ended_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    idempotency_key: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class CallSummary(Base, TimestampMixin):
    """Call summary generated post-call."""

    __tablename__ = "call_summaries"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    call_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("calls.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    summary_text: Mapped[str] = mapped_column(Text, nullable=False)
    key_points: Mapped[list[str] | None] = mapped_column(JSONB, nullable=True)
    action_items: Mapped[list[str] | None] = mapped_column(JSONB, nullable=True)
    customer_intent: Mapped[str | None] = mapped_column(String(100), nullable=True)
    resolution_status: Mapped[str | None] = mapped_column(String(50), nullable=True)
    model_used: Mapped[str | None] = mapped_column(String(100), nullable=True)


class PostCallJob(Base, TimestampMixin):
    """Durable post-call processing job, one per call."""

    __tablename__ = "post_call_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    call_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("calls.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending", index=True)
    mode: Mapped[str] = mapped_column(String(32), nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    next_attempt_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )
    locked_until: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )
    last_error: Mapped[str | None] = mapped_column(String(255), nullable=True)
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class CallRecording(Base, TimestampMixin):
    """Call recording reference."""

    __tablename__ = "call_recordings"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    call_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("calls.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    engine_recording_id: Mapped[str | None] = mapped_column(
        String(128), unique=True, nullable=True, index=True
    )
    recording_url: Mapped[str] = mapped_column(Text, nullable=False)
    storage_provider: Mapped[str] = mapped_column(String(50), nullable=False)  # s3, supabase, etc.
    content_type: Mapped[str] = mapped_column(String(50), default="audio/wav", nullable=False)
    duration_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    file_size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)


class CallToolLog(Base):
    """Tool call log for a call."""

    __tablename__ = "call_tool_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    call_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("calls.id", ondelete="CASCADE"), nullable=False, index=True
    )
    tool_name: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    invocation_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    trace_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    schema_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    outcome: Mapped[str] = mapped_column(String(32), nullable=False, default="success", index=True)
    arguments: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    idempotency_key: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class HandoffRequest(Base, TimestampMixin):
    """Warm browser/PSTN handoff queue item owned by the control plane."""

    __tablename__ = "handoff_requests"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    establishment_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("establishments.id", ondelete="CASCADE"), nullable=False, index=True
    )
    call_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("calls.id", ondelete="CASCADE"), nullable=False, index=True
    )
    requested_by_user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    assigned_operator_user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    operator_session_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("operator_sessions.id", ondelete="SET NULL"), nullable=True
    )
    idempotency_key: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    lease_owner: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    locked_until: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued", index=True)
    mode: Mapped[str] = mapped_column(String(32), nullable=False, default="warm_browser")
    fallback_mode: Mapped[str] = mapped_column(String(32), nullable=False)
    handoff_e164: Mapped[str | None] = mapped_column(String(20), nullable=True)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    engine_handoff_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    media_session_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    signaling_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    fallback_status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending", index=True)
    fallback_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    fallback_result: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    fallback_last_error: Mapped[str | None] = mapped_column(String(255), nullable=True)
    fallback_next_attempt_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )
    fallback_started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    fallback_completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    trace_id: Mapped[str] = mapped_column(String(128), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    declined_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    cancelled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    failure_reason: Mapped[str | None] = mapped_column(String(255), nullable=True)

    __table_args__ = (
        UniqueConstraint(
            "establishment_id",
            "idempotency_key",
            name="uq_handoff_requests_establishment_idempotency_key",
        ),
    )


class OperatorSession(Base, TimestampMixin):
    """Operator availability/claim state for browser warm handoff."""

    __tablename__ = "operator_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    establishment_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("establishments.id", ondelete="CASCADE"), nullable=False, index=True
    )
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="available", index=True)
    display_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    current_handoff_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        UniqueConstraint(
            "establishment_id",
            "user_id",
            name="uq_operator_sessions_establishment_user",
        ),
    )


class WhatsAppCallPermission(Base, TimestampMixin):
    """Tenant-scoped permission gate for WhatsApp outbound calling."""

    __tablename__ = "whatsapp_call_permissions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    establishment_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("establishments.id", ondelete="CASCADE"), nullable=False, index=True
    )
    phone_e164: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="requested", index=True)
    provider: Mapped[str] = mapped_column(String(32), nullable=False, default="meta")
    source: Mapped[str] = mapped_column(String(64), nullable=False, default="manual")
    provider_request_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    requested_by_user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    requested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    granted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revocation_reason: Mapped[str | None] = mapped_column(String(255), nullable=True)

    __table_args__ = (
        UniqueConstraint(
            "establishment_id",
            "phone_e164",
            "provider",
            name="uq_whatsapp_permissions_establishment_phone_provider",
        ),
    )
