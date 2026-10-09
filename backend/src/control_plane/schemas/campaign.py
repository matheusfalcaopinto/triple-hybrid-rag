"""Campaign schemas."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CampaignPace(BaseModel):
    """Campaign pacing configuration."""

    calls_per_minute: int = Field(2, ge=1, le=2)
    max_concurrent: int = Field(2, ge=1, le=2)


class CampaignSchedule(BaseModel):
    """Campaign schedule configuration."""

    timezone: str = "UTC"
    days: list[str] = ["mon", "tue", "wed", "thu", "fri"]
    start: str = "09:00"
    end: str = "18:00"


class CampaignCreate(BaseModel):
    """Create campaign request."""

    name: str = Field(..., min_length=1, max_length=255)
    agent_id: str
    agent_version_id: str | None = None
    provider: str = Field("twilio", pattern="^(twilio|meta|fake)$")
    channel: str = Field("pstn", pattern="^(pstn|whatsapp|browser)$")
    profile_id: str | None = None
    from_e164: str | None = Field(default=None, pattern=r"^\+[1-9]\d{1,14}$")
    lead_filter: dict[str, Any] | None = None
    pace: CampaignPace = Field(default_factory=lambda: CampaignPace())
    schedule: CampaignSchedule = Field(default_factory=lambda: CampaignSchedule())


class CampaignResponse(BaseModel):
    """Campaign response."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    establishment_id: str
    name: str
    agent_id: str
    agent_version_id: str | None = None
    provider: str = "twilio"
    channel: str = "pstn"
    profile_id: str | None = None
    from_e164: str | None = None
    status: str
    lead_filter: dict[str, Any] | None = None
    pace_config: CampaignPace
    schedule: CampaignSchedule
    total_leads: int = 0
    leads_contacted: int = 0
    leads_completed: int = 0
    started_at: datetime | None = None
    completed_at: datetime | None = None
    created_at: datetime | None = None


class CampaignUpdate(BaseModel):
    """Update campaign request."""

    name: str | None = None
    provider: str | None = Field(default=None, pattern="^(twilio|meta|fake)$")
    channel: str | None = Field(default=None, pattern="^(pstn|whatsapp|browser)$")
    profile_id: str | None = None
    from_e164: str | None = Field(default=None, pattern=r"^\+[1-9]\d{1,14}$")
    lead_filter: dict[str, Any] | None = None
    pace: CampaignPace | None = None
    schedule: CampaignSchedule | None = None


class CampaignsListResponse(BaseModel):
    """List of campaigns."""

    items: list[CampaignResponse]


class CampaignAttemptResponse(BaseModel):
    """Durable campaign attempt lease/audit response."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    campaign_id: str
    enrollment_id: str
    lead_id: str
    call_id: str | None = None
    attempt_number: int
    status: str
    provider: str
    channel: str
    from_e164: str | None = None
    to_e164: str
    lease_owner: str | None = None
    locked_until: datetime | None = None
    next_attempt_at: datetime | None = None
    idempotency_key: str
    last_error: str | None = None
    created_at: datetime | None = None
