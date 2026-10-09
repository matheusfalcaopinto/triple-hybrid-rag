"""API key schemas."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ApiKeyCreateRequest(BaseModel):
    """Create a tenant-scoped product API key."""

    establishment_id: str | None = None
    name: str = Field(..., min_length=1, max_length=255)
    scopes: list[str] = Field(default_factory=list)
    rate_limit_per_minute: int | None = Field(default=None, ge=1, le=600)
    rate_limit: int | None = Field(default=None, ge=1, le=600)
    expires_at: datetime | None = None
    expires_in_days: int | None = Field(default=None, ge=1, le=3650)


class ApiKeyToggleRequest(BaseModel):
    """Toggle an API key between active and disabled."""

    enabled: bool | None = None
    is_active: bool | None = None


class ApiKeyResponse(BaseModel):
    """API key metadata. The raw key and hash are intentionally absent."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    establishment_id: str
    name: str
    key_prefix: str
    prefix: str
    status: str
    rate_limit_per_minute: int
    rate_limit: int
    scopes: list[str]
    created_by_user_id: str | None = None
    created_at: datetime | None = None
    last_used_at: datetime | None = None
    expires_at: datetime | None = None
    revoked_at: datetime | None = None
    is_active: bool


class ApiKeyCreatedResponse(ApiKeyResponse):
    """Create/rotate response. The secret is returned exactly once."""

    secret: str
    key: str


class ApiKeyMessageResponse(BaseModel):
    """Simple mutation response."""

    message: str
