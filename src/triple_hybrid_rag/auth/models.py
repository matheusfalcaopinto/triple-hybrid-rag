"""
Auth system data models.

Dataclasses for internal state (User, TenantMembership, AuthSession) and
Pydantic models for API request/response validation (LoginRequest, …).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from pydantic import BaseModel


# ═══════════════════════════════════════════════════════════════════════════════
# DATACLASSES — Internal data containers
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class User:
    """Represents a user account."""

    id: str
    email: str
    password_hash: str
    display_name: str | None = None
    is_admin: bool = False
    password_changed_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass
class TenantMembership:
    """Links a user to a tenant with a specific role."""

    user_id: str
    tenant_id: str
    role: Literal["owner", "member"]
    joined_at: datetime | None = None


@dataclass
class AuthSession:
    """Represents an authenticated user session."""

    session_id: str
    user_id: str
    tenant_id: str | None = None
    email: str = ""
    is_admin: bool = False
    roles: list[str] = field(default_factory=list)
    expires_at: datetime | None = None


# ═══════════════════════════════════════════════════════════════════════════════
# PYDANTIC MODELS — Request / response validation
# ═══════════════════════════════════════════════════════════════════════════════


class UserPublic(BaseModel):
    """Public user information exposed via the API."""

    id: str
    email: str
    display_name: str | None = None
    is_admin: bool = False
    created_at: datetime | None = None


class TenantSummary(BaseModel):
    """Compact tenant representation for API responses."""

    id: str
    display_name: str
    role: str


class LoginRequest(BaseModel):
    """Login credentials submitted by the client."""

    email: str
    password: str


class LoginResponse(BaseModel):
    """Successful login payload returned to the client."""

    session_id: str
    user: UserPublic
    tenants: list[TenantSummary]


class UserWithTenants(BaseModel):
    """Authenticated user profile returned by the /me endpoint."""

    id: str
    email: str
    display_name: str | None = None
    is_admin: bool = False
    created_at: datetime | None = None
    tenants: list[TenantSummary]


# Rebuild models with forward references for Pydantic v2 compatibility.
_ = LoginResponse.model_rebuild()
_ = UserWithTenants.model_rebuild()
