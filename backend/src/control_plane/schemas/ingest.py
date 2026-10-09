"""Ingest schemas for runtime -> backend events.

``CallEngineEventEnvelopeV1`` is the frozen engine/control-plane protocol. The
legacy ``IngestCallEventRequest`` remains available until the P0.4 inbox
reducer replaces the old runtime-shaped endpoint atomically.
"""

from datetime import datetime
from typing import Annotated, Any, ClassVar, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter, model_validator


class CallInfo(BaseModel):
    """Call information from runtime."""

    provider: str = "twilio"
    provider_call_sid: str
    direction: str  # inbound, outbound
    from_e164: str
    to_e164: str


class TranscriptSegmentPayload(BaseModel):
    """Transcript segment payload."""

    segment_id: str
    speaker: str  # customer, agent, system
    text: str
    started_at: datetime
    ended_at: datetime
    confidence: float | None = None


class ToolCalledPayload(BaseModel):
    """Tool called payload."""

    tool_name: str
    arguments: dict[str, Any] | None = None


class ToolResultPayload(BaseModel):
    """Tool result payload."""

    tool_name: str
    result: dict[str, Any] | None = None
    error: str | None = None
    duration_ms: int | None = None


class RecordingAvailablePayload(BaseModel):
    """Recording available payload."""

    recording_url: str
    storage_provider: str = "s3"
    content_type: str = "audio/wav"
    duration_seconds: int | None = None


class CallStartedPayload(BaseModel):
    """Call started payload."""

    started_at: datetime


class CallEndedPayload(BaseModel):
    """Call ended payload."""

    ended_at: datetime
    duration_seconds: int
    final_status: str
    hangup_by: str | None = None


class RuntimeErrorPayload(BaseModel):
    """Runtime error payload."""

    component: str  # stt, tts, llm, transport
    message: str
    fatal: bool = False


class CallEventPayload(BaseModel):
    """Union of all event payloads."""

    # Generic event fields
    id: str
    type: Literal[
        "call_started",
        "call_ended",
        "transcript_segment",
        "tool_called",
        "tool_result",
        "recording_available",
        "runtime_error",
    ]
    occurred_at: datetime
    idempotency_key: str
    payload: dict[str, Any]


class IngestCallEventRequest(BaseModel):
    """Ingest call event request from runtime."""

    runtime_id: str
    establishment_id: str
    agent_id: str
    agent_version_id: str | None = None
    call: CallInfo
    event: CallEventPayload


class IngestResponse(BaseModel):
    """Ingest response."""

    status: str = "accepted"
    event_id: str | None = None
    engine_call_id: str | None = None
    projected_sequence: int | None = None
    projected_events: int = 0


class ReplayResponse(BaseModel):
    """Replay response for deterministic internal projection rebuilds."""

    status: str
    engine_call_id: str
    call_id: str | None = None
    replayed_events: int
    projected_sequence: int | None = None


CALL_ENGINE_SCHEMA_VERSION = 1

EngineProviderV1 = Literal["twilio", "fake"]
EngineProviderV2 = Literal["twilio", "meta", "fake"]
EngineChannel = Literal["pstn", "whatsapp", "browser"]

EngineEventType = Literal[
    "call.created",
    "call.ringing",
    "call.in_progress",
    "call.answered",
    "call.ended",
    "call.failed",
    "amd.classified",
    "transcript.segment",
    "tool.started",
    "tool.completed",
    "recording.available",
    "runtime.error",
]
EngineEventTypeV2 = EngineEventType | Literal["call.handoff"]


class StrictContractModel(BaseModel):
    """Reject protocol drift outside explicitly extensible metadata objects."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")


class CallCreatedPayloadV1(StrictContractModel):
    direction: Literal["inbound", "outbound"]
    status: Literal["created", "dialing"]
    provider_status: str | None = Field(default=None, max_length=64)
    from_e164: str = Field(min_length=1, max_length=32)
    to_e164: str = Field(min_length=1, max_length=32)
    agent_id: str = Field(min_length=1, max_length=128)
    agent_version_id: str | None = Field(default=None, max_length=128)
    runtime_id: str | None = Field(default=None, max_length=128)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CallRingingPayloadV1(StrictContractModel):
    status: Literal["ringing"]
    provider_status: str | None = Field(default=None, max_length=64)
    ringing_at: AwareDatetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CallInProgressPayloadV1(StrictContractModel):
    status: Literal["in_progress"]
    provider_status: str | None = Field(default=None, max_length=64)
    started_at: AwareDatetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class CallAnsweredPayloadV1(StrictContractModel):
    status: Literal["in_progress"]
    answered_at: AwareDatetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class CallEndedPayloadV1(StrictContractModel):
    status: Literal["completed", "canceled"]
    provider_status: str | None = Field(default=None, max_length=64)
    ended_at: AwareDatetime
    duration_seconds: int = Field(ge=0)
    hangup_by: str | None = Field(default=None, max_length=64)
    outcome_classification: Literal[
        "answered", "voicemail", "fax", "failed", "unknown"
    ] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CallFailedPayloadV1(StrictContractModel):
    status: Literal["failed"]
    provider_status: str | None = Field(default=None, max_length=64)
    ended_at: AwareDatetime
    failure_class: Literal[
        "busy", "no_answer", "provider_error", "provider_timeout", "internal_error"
    ]
    failure_reason: str | None = Field(default=None, max_length=2048)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AmdClassifiedPayloadV1(StrictContractModel):
    classification: Literal["human", "machine", "fax", "unknown", "timeout", "error"]
    raw_result: str | None = Field(default=None, max_length=128)
    confidence: float | None = Field(default=None, ge=0, le=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TranscriptSegmentPayloadV1(StrictContractModel):
    segment_id: str = Field(min_length=1, max_length=128)
    speaker: Literal["customer", "agent", "system"]
    text: str = Field(max_length=65536)
    started_at: AwareDatetime
    ended_at: AwareDatetime
    confidence: float | None = Field(default=None, ge=0, le=1)
    is_final: bool
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_time_order(self) -> "TranscriptSegmentPayloadV1":
        if self.ended_at < self.started_at:
            raise ValueError("ended_at must not precede started_at")
        return self


class ToolStartedPayloadV1(StrictContractModel):
    invocation_id: UUID
    tool_name: str = Field(pattern=r"^[a-zA-Z0-9_.:-]{1,128}$")
    started_at: AwareDatetime
    arguments: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolCompletedPayloadV1(StrictContractModel):
    invocation_id: UUID
    tool_name: str = Field(pattern=r"^[a-zA-Z0-9_.:-]{1,128}$")
    status: Literal["succeeded", "failed", "timed_out"]
    completed_at: AwareDatetime
    duration_ms: int = Field(ge=0)
    result: dict[str, Any] | None = None
    error: str | None = Field(default=None, max_length=2048)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RecordingAvailablePayloadV1(StrictContractModel):
    recording_id: str = Field(min_length=1, max_length=128)
    provider_recording_sid: str | None = Field(default=None, max_length=128)
    artifact_uri: str = Field(min_length=1, max_length=2048)
    source_url: str | None = Field(default=None, max_length=2048)
    content_type: str = Field(pattern=r"^audio/[a-zA-Z0-9.+-]+$")
    duration_seconds: int | None = Field(default=None, ge=0)
    size_bytes: int | None = Field(default=None, ge=0)
    retention_until: AwareDatetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RuntimeErrorPayloadV1(StrictContractModel):
    component: Literal[
        "provider", "media", "stt", "tts", "llm", "tool", "recording", "post_call", "engine"
    ]
    severity: Literal["warning", "error", "critical"]
    code: str | None = Field(default=None, max_length=128)
    message: str = Field(min_length=1, max_length=2048)
    fatal: bool
    metadata: dict[str, Any] = Field(default_factory=dict)


class WarmHandoffRequestedPayloadV2(StrictContractModel):
    """Audit the persisted warm-bridge request, not successful takeover."""

    source_event_type: Literal["handoff.requested"]
    handoff_id: str = Field(min_length=1, max_length=128)
    engine_handoff_id: str = Field(min_length=1, max_length=128)
    media_session_id: str = Field(min_length=1, max_length=128)
    operator_user_id: str = Field(min_length=1, max_length=128)
    expires_at: AwareDatetime
    state: str = Field(min_length=1, max_length=64)
    fallback_mode: str = Field(min_length=1, max_length=64)
    handoff_e164: str | None = Field(default=None, max_length=32)
    metadata: dict[str, Any] = Field(default_factory=dict)


class FallbackHandoffRequestedPayloadV2(StrictContractModel):
    """Audit a requested PSTN transfer without declaring the call complete."""

    source_event_type: Literal["handoff.fallback.transfer_requested"]
    handoff_e164: str = Field(pattern=r"^\+[1-9]\d{7,14}$", max_length=32)
    reason: str | None = Field(default=None, max_length=255)
    metadata: dict[str, Any] = Field(default_factory=dict)


CallHandoffPayloadV2 = Annotated[
    WarmHandoffRequestedPayloadV2 | FallbackHandoffRequestedPayloadV2,
    Field(discriminator="source_event_type"),
]
HANDOFF_PAYLOAD_ADAPTER: TypeAdapter[CallHandoffPayloadV2] = TypeAdapter(CallHandoffPayloadV2)


EVENT_PAYLOAD_MODELS_V1: dict[EngineEventType, type[StrictContractModel]] = {
    "call.created": CallCreatedPayloadV1,
    "call.ringing": CallRingingPayloadV1,
    "call.in_progress": CallInProgressPayloadV1,
    "call.answered": CallAnsweredPayloadV1,
    "call.ended": CallEndedPayloadV1,
    "call.failed": CallFailedPayloadV1,
    "amd.classified": AmdClassifiedPayloadV1,
    "transcript.segment": TranscriptSegmentPayloadV1,
    "tool.started": ToolStartedPayloadV1,
    "tool.completed": ToolCompletedPayloadV1,
    "recording.available": RecordingAvailablePayloadV1,
    "runtime.error": RuntimeErrorPayloadV1,
}


class CallEngineEventEnvelopeV1(StrictContractModel):
    """Versioned, strictly validated call-engine event envelope."""

    event_id: UUID
    schema_version: Literal[1] = 1
    event_type: EngineEventType
    occurred_at: AwareDatetime
    sequence: int = Field(ge=1)
    product_call_id: UUID
    engine_call_id: UUID
    provider: EngineProviderV1
    provider_call_sid: str | None = Field(default=None, min_length=1, max_length=128)
    tenant_id: str = Field(min_length=1, max_length=128)
    trace_id: str = Field(min_length=1, max_length=128)
    payload: dict[str, Any]

    @model_validator(mode="after")
    def validate_typed_payload(self) -> "CallEngineEventEnvelopeV1":
        payload_model = EVENT_PAYLOAD_MODELS_V1[self.event_type]
        validated = payload_model.model_validate(self.payload)
        self.payload = validated.model_dump(mode="json")
        return self


class CallEngineEventEnvelopeV2(StrictContractModel):
    """Call-engine event envelope with explicit provider/channel separation."""

    event_id: UUID
    schema_version: Literal[2]
    event_type: EngineEventTypeV2
    occurred_at: AwareDatetime
    sequence: int = Field(ge=1)
    product_call_id: UUID
    engine_call_id: UUID
    provider: EngineProviderV2
    channel: EngineChannel
    provider_call_sid: str | None = Field(default=None, min_length=1, max_length=128)
    tenant_id: str = Field(min_length=1, max_length=128)
    trace_id: str = Field(min_length=1, max_length=128)
    payload: dict[str, Any]

    @model_validator(mode="after")
    def validate_typed_payload_and_channel(self) -> "CallEngineEventEnvelopeV2":
        _validate_provider_channel(self.provider, self.channel)
        validated: StrictContractModel
        if self.event_type == "call.handoff":
            validated = HANDOFF_PAYLOAD_ADAPTER.validate_python(self.payload)
        else:
            payload_model = EVENT_PAYLOAD_MODELS_V1[self.event_type]
            validated = payload_model.model_validate(self.payload)
        self.payload = validated.model_dump(mode="json")
        return self


CallEngineEventEnvelope = CallEngineEventEnvelopeV1 | CallEngineEventEnvelopeV2
CallEngineEventBody = Annotated[CallEngineEventEnvelope, Field(discriminator="schema_version")]

CALL_ENGINE_EVENT_ADAPTER: TypeAdapter[CallEngineEventEnvelope] = TypeAdapter(
    CallEngineEventBody
)


def parse_call_engine_event(raw_event: dict[str, Any]) -> CallEngineEventEnvelope:
    """Validate one raw call-engine event envelope across supported schema versions."""
    return CALL_ENGINE_EVENT_ADAPTER.validate_python(raw_event)


def call_engine_event_channel(envelope: CallEngineEventEnvelope) -> str:
    """Return the product channel for one call-engine event."""
    return envelope.channel if isinstance(envelope, CallEngineEventEnvelopeV2) else "pstn"


def _validate_provider_channel(provider: str, channel: str) -> None:
    allowed = {
        "twilio": {"pstn", "whatsapp"},
        "meta": {"whatsapp"},
        "fake": {"pstn", "whatsapp", "browser"},
    }
    if channel not in allowed.get(provider, set()):
        raise ValueError(f"provider {provider} does not support channel {channel}")
