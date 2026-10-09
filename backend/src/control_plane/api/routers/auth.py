"""Authentication routes."""

from datetime import UTC, datetime
from typing import Annotated, cast

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from control_plane.auth.deps import get_current_user
from control_plane.auth.jwt import (
    DUMMY_PASSWORD_HASH,
    PasswordVerificationUnavailableError,
    create_access_token,
    verify_password_async,
)
from control_plane.auth.login_limiter import (
    LoginRateLimitError,
    login_rate_limiter,
)
from control_plane.config import settings
from control_plane.db.models.user import User
from control_plane.db.session import get_session
from control_plane.schemas.auth import (
    CurrentUserResponse,
    ForgotPasswordRequest,
    LoginRequest,
    LoginResponse,
    MeResponse,
    ResetPasswordRequest,
    UserMembership,
    UserResponse,
    UserRole,
)
from control_plane.schemas.common import SuccessResponse
from control_plane.services.capabilities import capability_unavailable

router = APIRouter()


@router.post("/login", response_model=LoginResponse)
async def login(
    request: LoginRequest,
    http_request: Request,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> LoginResponse:
    """Authenticate user and return access token."""
    try:
        await login_rate_limiter.check(
            email=str(request.email),
            source_ip=_source_ip(http_request),
        )
    except LoginRateLimitError as exc:
        raise _login_rate_limit_http_error(exc) from exc

    # Find user by email
    result = await session.execute(
        select(User)
        .options(selectinload(User.memberships))
        .where(User.email == str(request.email))
    )
    user = result.scalar_one_or_none()

    try:
        password_matches = await verify_password_async(
            request.password,
            user.hashed_password if user is not None else DUMMY_PASSWORD_HASH,
        )
    except PasswordVerificationUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "login_verifier_unavailable", "message": "Login verifier unavailable"},
        ) from exc

    if not user or not password_matches:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is disabled",
        )

    # Update last login
    await session.execute(
        update(User)
        .where(User.id == user.id)
        .values(last_login_at=datetime.now(UTC))
    )

    # Build token payload
    memberships = [
        {"establishment_id": m.establishment_id, "role": m.role}
        for m in user.memberships
    ]
    token_data = {
        "sub": user.id,
        "email": user.email,
        "is_superuser": user.is_superuser,
        "memberships": memberships,
    }

    access_token = create_access_token(token_data)

    return LoginResponse(
        access_token=access_token,
        token_type="bearer",
        expires_in=settings.jwt_access_token_expire_minutes * 60,
        user=UserResponse(
            id=user.id,
            email=user.email,
            display_name=user.display_name,
            is_active=user.is_active,
            default_establishment_id=user.default_establishment_id,
            created_at=user.created_at,
        ),
    )


def _source_ip(request: Request) -> str:
    client = request.client
    if client is None:
        return "unknown"
    return client.host or "unknown"


def _login_rate_limit_http_error(exc: LoginRateLimitError) -> HTTPException:
    status_code = (
        status.HTTP_429_TOO_MANY_REQUESTS
        if exc.code == "login_rate_limit_exceeded"
        else status.HTTP_503_SERVICE_UNAVAILABLE
    )
    headers = None
    if exc.retry_after_seconds is not None:
        headers = {"Retry-After": str(exc.retry_after_seconds)}
    return HTTPException(
        status_code=status_code,
        detail={"code": exc.code, "message": str(exc)},
        headers=headers,
    )


@router.post("/logout", response_model=SuccessResponse)
async def logout(
    user: Annotated[User, Depends(get_current_user)],
) -> SuccessResponse:
    """Logout current user (client should discard token)."""
    # In a JWT system, we just return success
    # The client is responsible for discarding the token
    return SuccessResponse(message="Logged out successfully")


@router.post("/forgot-password", response_model=SuccessResponse)
async def forgot_password(
    request: ForgotPasswordRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> SuccessResponse:
    """Request password reset email."""
    raise capability_unavailable("auth.password_reset")


@router.post("/reset-password", response_model=SuccessResponse)
async def reset_password(
    request: ResetPasswordRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> SuccessResponse:
    """Reset password using reset token."""
    raise capability_unavailable("auth.password_reset")


@router.get("/me", response_model=MeResponse)
async def get_me(
    user: Annotated[User, Depends(get_current_user)],
) -> MeResponse:
    """Get current user info."""
    memberships = [
        UserMembership(
            establishment_id=m.establishment_id,
            establishment_name=m.establishment.name if m.establishment else None,
            role=cast(UserRole, m.role),
        )
        for m in user.memberships
    ]

    return MeResponse(
        user=CurrentUserResponse(
            id=user.id,
            email=user.email,
            display_name=user.display_name,
            is_active=user.is_active,
            is_superuser=user.is_superuser,
            default_establishment_id=user.default_establishment_id,
            created_at=user.created_at,
        ),
        memberships=memberships,
    )
