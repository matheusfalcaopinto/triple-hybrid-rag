"""Agent simulation API schemas."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _uuid4_string(value: object) -> str:
    parsed = value if isinstance(value, UUID) else UUID(str(value))
    if parsed.version != 4:
        raise ValueError("Replay key must be a UUIDv4 value")
    return str(parsed)


class SimulationCreateRequest(BaseModel):
    """Create a pinned agent simulation."""

    model_config = ConfigDict(extra="forbid")

    client_request_key: str
    provider_mode: Literal["fake", "live"] = "fake"
    allow_live_provider: bool = False
    metadata: dict[str, object] | None = None

    @field_validator("client_request_key")
    @classmethod
    def validate_client_request_key(cls, value: object) -> str:
        return _uuid4_string(value)


class SimulationResponse(BaseModel):
    """Agent simulation response."""

    simulation_id: str
    establishment_id: str
    agent_id: str
    agent_version_id: str
    call_id: str
    engine_simulation_id: str | None = None
    provider_mode: str
    status: str
    created_at: datetime
    operation_status: Literal["pending", "succeeded", "failed", "uncertain"] = "succeeded"
    execution_state: Literal["ready", "blocked", "unavailable", "legacy"] = "ready"
    can_submit: bool = True
    status_url: str | None = None
    history_url: str | None = None
    pinned_version: str | None = None
    error_code: str | None = None
    reserved_at: datetime | None = None
    deadline_at: datetime | None = None
    finished_at: datetime | None = None
    runtime_mode: Literal["fake", "live"] | None = None
    effective_config: dict[str, object] | None = None


class SimulationToolInvocation(BaseModel):
    """Optional tool invocation included with a text turn."""

    tool_name: str = Field(min_length=1, max_length=100)
    arguments: dict[str, object] = Field(default_factory=dict)
    invocation_id: str = Field(min_length=1, max_length=128)
    schema_hash: str | None = Field(default=None, max_length=128)


class SimulationTurnRequest(BaseModel):
    """Text turn submitted by a frontend simulator."""

    model_config = ConfigDict(extra="forbid")

    client_turn_key: str
    message: str = Field(min_length=1, max_length=8000)
    execution_mode: Literal["conversation", "tool_diagnostic"] = "conversation"
    tool_invocations: list[SimulationToolInvocation] = Field(default_factory=list)

    @model_validator(mode="after")
    def require_explicit_tool_diagnostic(self) -> "SimulationTurnRequest":
        if self.tool_invocations and self.execution_mode != "tool_diagnostic":
            raise ValueError("manual tool_invocations require execution_mode=tool_diagnostic")
        if self.execution_mode == "tool_diagnostic" and not self.tool_invocations:
            raise ValueError("tool_diagnostic requires explicit tool_invocations")
        return self

    @field_validator("client_turn_key")
    @classmethod
    def validate_client_turn_key(cls, value: object) -> str:
        return _uuid4_string(value)


class SimulationToolResult(BaseModel):
    """Tool result returned for a simulator turn."""

    tool_name: str
    outcome: str
    result: dict[str, object] | None = None
    error: str | None = None
    audit_id: str | None = None
    tool_call_id: str | None = None


class SimulationTurnResponse(BaseModel):
    """Text turn response from the simulation engine."""

    turn_id: str
    simulation_id: str
    input_text: str | None = None
    engine_turn_id: str | None = None
    response_text: str | None = None
    tool_results: list[SimulationToolResult] = Field(default_factory=list)
    trace_id: str
    created_at: datetime
    operation_status: Literal["pending", "succeeded", "failed", "uncertain"] = "succeeded"
    execution_state: Literal["ready", "blocked", "unavailable", "legacy"] = "ready"
    can_submit: bool = True
    status_url: str | None = None
    history_url: str | None = None
    pinned_version: str | None = None
    sequence: int | None = None
    redacted_tool_outcomes: list[SimulationToolResult] = Field(default_factory=list)
    error_code: str | None = None
    reserved_at: datetime | None = None
    deadline_at: datetime | None = None
    finished_at: datetime | None = None
    execution_mode: Literal["conversation", "tool_diagnostic"] = "conversation"


class SimulationTurnHistoryResponse(BaseModel):
    """Ordered simulation turn history."""

    items: list[SimulationTurnResponse]
    next_cursor: str | None = None


class SimulationVoiceTicketResponse(BaseModel):
    """One-time browser voice signaling ticket."""

    simulation_id: str
    ticket: str
    expires_at: datetime
    signaling_url: str
    turn: dict[str, object] | None = None
    media_session_id: str | None = None
