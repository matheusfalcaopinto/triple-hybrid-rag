"""Call schemas."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class SentimentInfo(BaseModel):
    """Call sentiment information."""

    label: str | None = None  # positive, negative, neutral
    score: float | None = None
    computed_at: datetime | None = None


class CallArtifactStatuses(BaseModel):
    """Explicit state for call artifacts and post-call processing."""

    transcript: str = "pending"
    recording: str = "pending"
    post_call: str = "pending"


class CallResponse(BaseModel):
    """Call response."""

    model_config = ConfigDict(from_attributes=True)

    call_id: str
    product_call_id: str | None = None
    engine_call_id: str | None = None
    provider: str
    channel: str = "pstn"
    provider_call_sid: str | None = None
    outbound_dispatch_status: str | None = None
    establishment_id: str
    agent_id: str | None = None
    agent_version_id: str | None = None
    status: str
    direction: str
    from_e164: str
    to_e164: str
    started_at: datetime | None = None
    answered_at: datetime | None = None
    ended_at: datetime | None = None
    duration_seconds: int | None = None
    sentiment: SentimentInfo | None = None
    artifacts: CallArtifactStatuses = Field(default_factory=CallArtifactStatuses)
    hangup_by: str | None = None
    final_status: str | None = None


class CallsListResponse(BaseModel):
    """List of calls."""

    items: list[CallResponse]
    total: int | None = None
    cursor: str | None = None


class ActiveCallsResponse(BaseModel):
    """Active calls response."""

    items: list[CallResponse]


class CallEventResponse(BaseModel):
    """Call event response."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    call_id: str
    event_type: str
    occurred_at: datetime
    payload: dict[str, Any] | None = None


class TranscriptSegmentResponse(BaseModel):
    """Transcript segment response."""

    model_config = ConfigDict(from_attributes=True)

    segment_id: str
    speaker: str  # customer, agent, system
    text: str
    started_at: datetime
    ended_at: datetime
    confidence: float | None = None


class TranscriptResponse(BaseModel):
    """Transcript response with cursor pagination."""

    call_id: str
    items: list[TranscriptSegmentResponse]
    cursor: str | None = None
    is_complete: bool = False


class OutboundCallRequest(BaseModel):
    """Outbound call request."""

    to_e164: str = Field(..., pattern=r"^\+[1-9]\d{1,14}$")
    from_e164: str | None = None  # Use default if not provided
    provider: Literal["twilio", "meta", "fake"] = "twilio"
    channel: Literal["pstn", "whatsapp", "browser"] = "pstn"
    agent_id: str | None = None
    agent_version_id: str | None = None
    lead_id: str | None = None
    campaign_id: str | None = None
    idempotency_key: str | None = Field(
        default=None,
        min_length=8,
        max_length=255,
    )


class CallHandoffRequest(BaseModel):
    """Call handoff request."""

    reason: str | None = None
    mode: Literal["warm_browser"] = "warm_browser"
    idempotency_key: str | None = Field(default=None, min_length=8, max_length=255)


class CallHandoffResponse(BaseModel):
    """Call handoff response."""

    call_id: str
    handoff_id: str
    status: str
    mode: str
    fallback_mode: str
    fallback_status: str = "pending"
    fallback_attempts: int = 0
    fallback_result: dict[str, Any] | None = None
    fallback_next_attempt_at: datetime | None = None
    fallback_completed_at: datetime | None = None
    handoff_e164: str | None = None
    media_session_id: str | None = None
    media_ticket: str | None = None
    media_ticket_expires_at: datetime | None = None
    turn: dict[str, object] | None = None
    signaling_url: str | None = None
    expires_at: datetime
    trace_id: str


class HandoffQueueItem(BaseModel):
    """Operator queue item for warm handoff."""

    handoff_id: str
    call_id: str
    establishment_id: str
    status: str
    mode: str
    fallback_mode: str
    fallback_status: str = "pending"
    fallback_attempts: int = 0
    fallback_result: dict[str, Any] | None = None
    fallback_next_attempt_at: datetime | None = None
    fallback_completed_at: datetime | None = None
    reason: str | None = None
    handoff_e164: str | None = None
    requested_by_user_id: str | None = None
    assigned_operator_user_id: str | None = None
    media_session_id: str | None = None
    signaling_url: str | None = None
    created_at: datetime
    expires_at: datetime
    claimed_at: datetime | None = None
    trace_id: str


class HandoffQueueResponse(BaseModel):
    """Tenant-scoped handoff queue."""

    items: list[HandoffQueueItem]


class OperatorSessionRequest(BaseModel):
    """Operator heartbeat/availability update."""

    status: Literal["available", "busy", "offline"] = "available"
    display_name: str | None = Field(default=None, max_length=255)


class OperatorSessionResponse(BaseModel):
    """Operator session response."""

    operator_session_id: str
    establishment_id: str
    user_id: str
    status: str
    display_name: str | None = None
    current_handoff_id: str | None = None
    last_seen_at: datetime


class HandoffClaimRequest(BaseModel):
    """Claim request for one queued handoff."""

    operator_session_id: str | None = None


class HandoffDeclineRequest(BaseModel):
    """Decline request for one queued/claimed handoff."""

    reason: str | None = Field(default=None, max_length=255)


class WhatsAppCallPermissionRequest(BaseModel):
    """Create or refresh a WhatsApp outbound call permission request."""

    phone_e164: str = Field(..., pattern=r"^\+[1-9]\d{1,14}$")
    provider: Literal["meta", "twilio", "fake"] = "meta"
    source: str = Field(default="manual", max_length=64)
    provider_request_id: str | None = Field(default=None, max_length=128)
    evidence: dict[str, object] = Field(default_factory=dict)


class WhatsAppCallPermissionGrantRequest(BaseModel):
    """Admin/system grant for a requested WhatsApp outbound call permission."""

    provider: Literal["meta", "twilio", "fake"] = "meta"
    source: str = Field(default="provider_callback", max_length=64)
    provider_request_id: str | None = Field(default=None, max_length=128)
    evidence: dict[str, object] = Field(default_factory=dict, min_length=1)
    expires_at: datetime | None = None


class WhatsAppCallPermissionResponse(BaseModel):
    """WhatsApp outbound permission status."""

    permission_id: str
    establishment_id: str
    phone_e164: str
    status: str
    provider: str
    source: str
    provider_request_id: str | None = None
    requested_at: datetime
    granted_at: datetime | None = None
    expires_at: datetime | None = None
    revoked_at: datetime | None = None
    revocation_reason: str | None = None


class WhatsAppCallPermissionRevokeRequest(BaseModel):
    """Revoke a WhatsApp outbound call permission."""

    reason: str | None = Field(default=None, max_length=255)
