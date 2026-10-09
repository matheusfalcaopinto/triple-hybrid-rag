"""Agent schemas."""

from collections.abc import Mapping
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

_LEGACY_RUNTIME_POLICY_KEYS = frozenset({"allowlist", "writes_enabled", "schema_hashes"})
MAX_AGENT_PROMPT_CHARS = 131_072


class ModelConfig(BaseModel):
    """LLM model configuration."""

    model_config = ConfigDict(extra="forbid")

    provider: str = "openai"
    model: str = "gpt-4.1-mini"
    temperature: float = Field(0.7, ge=0, le=2)
    max_tokens: int = Field(1024, ge=1, le=128000)
    base_url: str | None = Field(default=None, max_length=2048)
    thinking: dict[str, str] | StrictBool | None = None
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh"] | None = None

    @model_validator(mode="after")
    def validate_thinking(self) -> "ModelConfig":
        if self.thinking is not None and self.reasoning_effort is not None:
            raise ValueError("thinking and reasoning_effort are mutually exclusive")
        if isinstance(self.thinking, dict) and self.thinking not in (
            {"type": "enabled"}, {"type": "disabled"},
        ):
            raise ValueError("thinking must specify type=enabled or type=disabled")
        return self


class ToolConfig(BaseModel):
    """Tool configuration."""

    model_config = ConfigDict(extra="allow")

    enabled: bool = False
    config: dict[str, Any] | None = None


class RuntimeToolsConfig(BaseModel):
    """Runtime tool gateway policy."""

    model_config = ConfigDict(extra="forbid")

    allowlist: list[str] | None = None
    writes_enabled: StrictBool = False
    schema_hashes: dict[str, str] = Field(default_factory=dict)
    silent_tools: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_silent_tools(self) -> "RuntimeToolsConfig":
        if len(set(self.silent_tools)) != len(self.silent_tools) or any(
            name not in (self.allowlist or []) for name in self.silent_tools
        ):
            raise ValueError("silent_tools must be unique names from the explicit allowlist")
        return self


class ToolsConfig(BaseModel):
    """All tools configuration."""

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_runtime_policy(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        normalized = dict(value)
        legacy_policy = {
            key: normalized.pop(key) for key in _LEGACY_RUNTIME_POLICY_KEYS if key in normalized
        }
        if legacy_policy and "runtime_tools" not in normalized:
            normalized["runtime_tools"] = legacy_policy
        elif legacy_policy and isinstance(normalized.get("runtime_tools"), Mapping):
            normalized["runtime_tools"] = dict(normalized["runtime_tools"])
        return normalized

    email: ToolConfig = Field(default_factory=lambda: ToolConfig(enabled=False))
    calendar: ToolConfig = Field(default_factory=lambda: ToolConfig(enabled=False))
    whatsapp_messaging: ToolConfig = Field(default_factory=lambda: ToolConfig(enabled=False))
    crm_lookup: ToolConfig = Field(default_factory=lambda: ToolConfig(enabled=False))
    crm_write: ToolConfig = Field(default_factory=lambda: ToolConfig(enabled=False))
    handoff: ToolConfig = Field(default_factory=lambda: ToolConfig(enabled=False))
    whatsapp_calling: ToolConfig = Field(default_factory=lambda: ToolConfig(enabled=False))
    runtime_tools: RuntimeToolsConfig = Field(default_factory=RuntimeToolsConfig)


class AgentCreate(BaseModel):
    """Create agent request."""

    name: str = Field(..., min_length=1, max_length=255)
    description: str | None = None


class AgentResponse(BaseModel):
    """Agent response."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    establishment_id: str
    name: str
    description: str | None = None
    is_active: bool = True
    active_version_id: str | None = None
    created_at: datetime | None = None


class AgentUpdate(BaseModel):
    """Update agent request."""

    name: str | None = None
    description: str | None = None
    is_active: bool | None = None


class AgentVersionCreate(BaseModel):
    """Create agent version request."""

    name: str = Field(..., min_length=1, max_length=100)  # e.g., "v1"
    prompt: str = Field(..., min_length=1, max_length=MAX_AGENT_PROMPT_CHARS)
    model: ModelConfig = Field(default_factory=lambda: ModelConfig())
    tools: ToolsConfig = Field(default_factory=lambda: ToolsConfig())


class AgentVersionResponse(BaseModel):
    """Agent version response."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    agent_id: str
    name: str
    status: str  # draft, published, archived
    prompt: str
    llm_config: ModelConfig
    tools_config: ToolsConfig
    published_at: datetime | None = None
    created_at: datetime | None = None


class AgentVersionPublish(BaseModel):
    """Publish version response."""

    agent_id: str
    active_version_id: str
    previous_version_id: str | None = None


class AgentDeploymentResponse(BaseModel):
    """Agent deployment response."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    agent_id: str
    version_id: str
    runtime_id: str
    status: str
    deployed_at: datetime | None = None


class AgentsListResponse(BaseModel):
    """List of agents."""

    items: list[AgentResponse]
