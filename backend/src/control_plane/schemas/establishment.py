"""Establishment schemas."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from control_plane.timezones import validate_service_timezone


class PhoneNumberResponse(BaseModel):
    """Phone number response."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    e164: str
    provider: str
    channel: str = "pstn"
    routing_agent_id: str | None = None
    is_active: bool = True
    display_name: str | None = None


class BusinessHours(BaseModel):
    """Business hours configuration."""

    days: list[str]  # ["mon", "tue", ...]
    start: str  # "08:00"
    end: str  # "22:00"


class TelephonyPolicyResponse(BaseModel):
    """Telephony policy response."""

    establishment_id: str
    inbound_numbers: list[PhoneNumberResponse] = []
    handoff_e164: str | None = None
    max_call_duration_seconds: int = 900
    business_hours: list[BusinessHours] | None = None
    blacklist_e164: list[str] | None = None


class TelephonyPolicyUpdate(BaseModel):
    """Telephony policy update request."""

    handoff_e164: str | None = None
    max_call_duration_seconds: int | None = None
    business_hours: list[BusinessHours] | None = None
    blacklist_e164: list[str] | None = None


class EstablishmentCreate(BaseModel):
    """Create establishment request."""

    name: str = Field(..., min_length=1, max_length=255)
    timezone: str = "UTC"
    locale: str = "en-US"

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        return validate_service_timezone(value)


class EstablishmentResponse(BaseModel):
    """Establishment response."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    timezone: str
    locale: str
    is_active: bool = True
    billing_plan: str | None = None
    billing_status: str | None = None
    member_count: int | None = None
    agent_count: int | None = None
    created_at: datetime | None = None


class EstablishmentUpdate(BaseModel):
    """Update establishment request."""

    name: str | None = None
    timezone: str | None = None
    locale: str | None = None
    is_active: bool | None = None

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str | None) -> str | None:
        return validate_service_timezone(value) if value is not None else None


class EstablishmentsListResponse(BaseModel):
    """List of establishments."""

    items: list[EstablishmentResponse]


class EstablishmentCrmBindingResponse(BaseModel):
    """Non-secret CRM binding response."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    establishment_id: str
    provider: str
    external_account_id: str
    display_name: str | None = None
    selection_source: str = "manual"
    is_active: bool = True
    routes: dict[str, Any] | None = None
    defaults: dict[str, Any] | None = None
    created_at: datetime | None = None
