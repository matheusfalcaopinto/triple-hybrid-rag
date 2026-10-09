"""Auth schemas."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field

UserRole = Literal["admin", "operator", "viewer"]


class LoginRequest(BaseModel):
    """Login request."""

    email: EmailStr
    password: str = Field(..., min_length=8)


# Alias for compatibility
UserLogin = LoginRequest


class UserCreate(BaseModel):
    """User registration request."""

    email: EmailStr
    password: str = Field(..., min_length=8)
    full_name: str = Field(..., min_length=1, max_length=100)


class LoginResponse(BaseModel):
    """Login response."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: "UserResponse"


class ForgotPasswordRequest(BaseModel):
    """Forgot password request."""

    email: EmailStr


class ResetPasswordRequest(BaseModel):
    """Reset password request."""

    token: str
    new_password: str = Field(..., min_length=8)


class UserMembership(BaseModel):
    """User membership in an establishment."""

    establishment_id: str
    establishment_name: str | None = None
    role: UserRole


class UserResponse(BaseModel):
    """User response."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    email: str
    display_name: str
    is_active: bool = True
    default_establishment_id: str | None = None
    created_at: datetime | None = None


class EstablishmentUserResponse(UserResponse):
    """User response with tenant-scoped membership identity."""

    establishment_id: str
    role: UserRole


class CurrentUserResponse(UserResponse):
    """Authenticated current-user response with global account flags."""

    is_superuser: bool = False


class MeResponse(BaseModel):
    """Current user info response."""

    user: CurrentUserResponse
    memberships: list[UserMembership]


class UserInviteRequest(BaseModel):
    """User invitation request."""

    email: EmailStr
    role: UserRole


class UserInviteResponse(BaseModel):
    """User invitation response."""

    invitation_id: str
    status: Literal["added", "pending"]


class UserUpdate(BaseModel):
    """User update request."""

    model_config = ConfigDict(extra="forbid")

    display_name: str | None = None


class UserMembershipUpdate(BaseModel):
    """Tenant-scoped user membership update request."""

    role: UserRole


class ApiKeyResponse(BaseModel):
    """Hashed API key metadata response; the raw secret is never returned here."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    establishment_id: str
    name: str
    key_prefix: str
    status: str
    rate_limit_per_minute: int = 60
    scopes: list[str] | None = None
    created_by_user_id: str | None = None
    created_at: datetime | None = None
    last_used_at: datetime | None = None
    expires_at: datetime | None = None
    revoked_at: datetime | None = None


# Required for forward reference
LoginResponse.model_rebuild()
