"""Internal runtime tool schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ToolOutcome = Literal["success", "failure", "denied", "duplicate"]


class ToolExecutionRequest(BaseModel):
    """Request sent by OpenCall to execute one tenant-scoped product tool."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["control-plane.tool_execution.v1"] = (
        "control-plane.tool_execution.v1"
    )
    call_id: str
    tool_name: str = Field(min_length=1, max_length=100)
    arguments: dict[str, object] = Field(default_factory=dict)
    invocation_id: str = Field(min_length=1, max_length=128)
    trace_id: str | None = Field(default=None, max_length=128)
    schema_hash: str | None = Field(default=None, max_length=128)


class ToolExecutionResponse(BaseModel):
    """Result returned to the call engine runtime tool executor."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["control-plane.tool_execution.v1"] = (
        "control-plane.tool_execution.v1"
    )
    call_id: str
    tool_name: str
    outcome: ToolOutcome
    result: dict[str, object] | None = None
    error: str | None = None
    audit_id: str
    idempotent_replay: bool = False
    occurred_at: datetime
