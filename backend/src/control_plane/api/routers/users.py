"""User management routes."""

from datetime import UTC, datetime, timedelta
from typing import Annotated, cast
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Path, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from control_plane.auth.deps import RoleChecker, get_current_user
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.user import EstablishmentUser, User, UserInvitation
from control_plane.db.session import get_session
from control_plane.schemas.auth import (
    EstablishmentUserResponse,
    UserInviteRequest,
    UserInviteResponse,
    UserMembership,
    UserMembershipUpdate,
    UserResponse,
    UserRole,
    UserUpdate,
)

router = APIRouter()

# Role checkers
require_admin = RoleChecker(["admin"])


async def _lock_establishment_and_require_admin(
    session: AsyncSession,
    user: User,
    establishment_id: str,
) -> Establishment:
    """Lock the tenant row and recheck the actor's current admin role."""
    establishment = await session.scalar(
        select(Establishment).where(Establishment.id == establishment_id).with_for_update()
    )
    if establishment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Establishment not found",
        )

    if user.is_superuser:
        return establishment

    # Authentication dependencies may have loaded memberships before this
    # transaction waited on the tenant lock. Re-read the actor's tenant role
    # after the lock so stale admin objects cannot authorize writes.
    actor_role = await session.scalar(
        select(EstablishmentUser.role)
        .execution_options(populate_existing=True)
        .where(
            EstablishmentUser.establishment_id == establishment_id,
            EstablishmentUser.user_id == user.id,
        )
    )
    if actor_role is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No access to this establishment",
        )
    if actor_role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Requires one of roles: admin",
        )

    return establishment


async def _count_tenant_admin_memberships(
    session: AsyncSession,
    establishment_id: str,
) -> int:
    """Count admin membership rows, preserving existing inactive-user semantics."""
    admin_count = await session.scalar(
        select(func.count(EstablishmentUser.id)).where(
            EstablishmentUser.establishment_id == establishment_id,
            EstablishmentUser.role == "admin",
        )
    )
    return int(admin_count or 0)


@router.get(
    "/establishments/{establishment_id}/users",
    response_model=list[EstablishmentUserResponse],
)
async def list_establishment_users(
    establishment_id: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> list[EstablishmentUserResponse]:
    """List users in an establishment."""
    establishment = await session.get(Establishment, establishment_id)
    if establishment is None:
        if user.is_superuser:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Establishment not found",
            )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No access to this establishment",
        )

    # Check access (any role can view users)
    if not user.is_superuser:
        membership = next(
            (m for m in user.memberships if m.establishment_id == establishment_id),
            None,
        )
        if not membership:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="No access to this establishment",
            )

    # Get users with memberships in this establishment
    result = await session.execute(
        select(User, EstablishmentUser.role)
        .join(EstablishmentUser)
        .where(EstablishmentUser.establishment_id == establishment_id)
    )
    rows = result.all()

    return [
        EstablishmentUserResponse(
            id=u.id,
            email=u.email,
            display_name=u.display_name,
            is_active=u.is_active,
            created_at=u.created_at,
            establishment_id=establishment_id,
            role=cast(UserRole, role),
        )
        for u, role in rows
    ]


@router.post(
    "/establishments/{establishment_id}/users",
    response_model=UserInviteResponse,
    status_code=status.HTTP_201_CREATED,
)
async def invite_user(
    establishment_id: Annotated[str, Path()],
    request: UserInviteRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(require_admin)],
) -> UserInviteResponse:
    """Invite a user to an establishment."""
    await _lock_establishment_and_require_admin(session, user, establishment_id)

    # Check if user already exists
    result = await session.execute(
        select(User).where(User.email == request.email)
    )
    existing_user = result.scalar_one_or_none()

    if existing_user:
        # Check if already a member
        result = await session.execute(
            select(EstablishmentUser).where(
                EstablishmentUser.user_id == existing_user.id,
                EstablishmentUser.establishment_id == establishment_id,
            )
        )
        if result.scalar_one_or_none():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="User is already a member of this establishment",
            )

        # Add existing user to establishment
        membership = EstablishmentUser(
            id=f"eu_{uuid4().hex[:12]}",
            establishment_id=establishment_id,
            user_id=existing_user.id,
            role=request.role,
        )
        session.add(membership)
        await session.flush()

        return UserInviteResponse(
            invitation_id=f"direct_{membership.id}",
            status="added",
        )

    # Create invitation for new user
    invitation = UserInvitation(
        id=f"inv_{uuid4().hex[:12]}",
        establishment_id=establishment_id,
        email=request.email,
        role=request.role,
        invited_by_user_id=user.id,
        token=uuid4().hex,
        expires_at=datetime.now(UTC) + timedelta(days=7),
    )
    session.add(invitation)
    await session.flush()

    return UserInviteResponse(
        invitation_id=invitation.id,
        status="pending",
    )


@router.patch(
    "/establishments/{establishment_id}/users/{user_id}",
    response_model=UserMembership,
)
async def update_establishment_user(
    establishment_id: Annotated[str, Path()],
    user_id: Annotated[str, Path()],
    request: UserMembershipUpdate,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(require_admin)],
) -> UserMembership:
    """Update a user's role within a single establishment."""
    await _lock_establishment_and_require_admin(session, user, establishment_id)

    membership = await session.scalar(
        select(EstablishmentUser)
        .options(selectinload(EstablishmentUser.establishment))
        .execution_options(populate_existing=True)
        .where(
            EstablishmentUser.establishment_id == establishment_id,
            EstablishmentUser.user_id == user_id,
        )
    )
    if membership is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User is not a member of this establishment",
        )

    if membership.role == "admin" and request.role != "admin":
        if await _count_tenant_admin_memberships(session, establishment_id) <= 1:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot remove the last admin from an establishment",
            )

    membership.role = request.role
    await session.flush()

    return UserMembership(
        establishment_id=membership.establishment_id,
        establishment_name=(
            membership.establishment.name if membership.establishment is not None else None
        ),
        role=membership.role,
    )


@router.delete(
    "/establishments/{establishment_id}/users/{user_id}",
    response_model=dict[str, str],
)
async def remove_establishment_user(
    establishment_id: Annotated[str, Path()],
    user_id: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(require_admin)],
) -> dict[str, str]:
    """Remove a user's membership from an establishment without deleting the account."""
    await _lock_establishment_and_require_admin(session, user, establishment_id)

    membership = await session.scalar(
        select(EstablishmentUser)
        .options(selectinload(EstablishmentUser.user))
        .execution_options(populate_existing=True)
        .where(
            EstablishmentUser.establishment_id == establishment_id,
            EstablishmentUser.user_id == user_id,
        )
    )
    if membership is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User is not a member of this establishment",
        )

    if membership.role == "admin":
        if await _count_tenant_admin_memberships(session, establishment_id) <= 1:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot remove the last admin from an establishment",
            )

    target_user = membership.user
    await session.delete(membership)
    if (
        target_user is not None
        and str(target_user.default_establishment_id) == str(establishment_id)
    ):
        target_user.default_establishment_id = None
    await session.flush()

    return {"message": "User removed from establishment"}


@router.patch("/users/{user_id}", response_model=UserResponse)
async def update_user(
    user_id: Annotated[str, Path()],
    request: UserUpdate,
    session: Annotated[AsyncSession, Depends(get_session)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> UserResponse:
    """Update a user (self or admin)."""
    # Get target user
    result = await session.execute(
        select(User).where(User.id == user_id)
    )
    target_user = result.scalar_one_or_none()

    if not target_user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    # Check authorization
    is_self = current_user.id == user_id
    is_admin = current_user.is_superuser

    if not is_self and not is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot modify other users",
        )

    # Update allowed fields
    if request.display_name is not None:
        target_user.display_name = request.display_name

    await session.flush()

    return UserResponse(
        id=target_user.id,
        email=target_user.email,
        display_name=target_user.display_name,
        is_active=target_user.is_active,
        created_at=target_user.created_at,
    )
