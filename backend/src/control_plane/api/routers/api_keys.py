"""Product API key management routes."""

from __future__ import annotations

from typing import Annotated, NoReturn

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.auth.deps import get_current_user
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.db.session import get_session
from control_plane.schemas.api_key import (
    ApiKeyCreatedResponse,
    ApiKeyCreateRequest,
    ApiKeyMessageResponse,
    ApiKeyResponse,
    ApiKeyToggleRequest,
)
from control_plane.services.api_key_service import ApiKeyError, api_key_service

router = APIRouter()


async def _require_admin(
    session: AsyncSession,
    user: User,
    establishment_id: str | None,
) -> str:
    resolved = establishment_id or user.default_establishment_id
    if not resolved:
        raise HTTPException(
            status_code=422,
            detail="establishment_id is required",
        )
    if user.is_superuser:
        return resolved
    membership = await session.scalar(
        select(EstablishmentUser).where(
            EstablishmentUser.user_id == user.id,
            EstablishmentUser.establishment_id == resolved,
        )
    )
    if membership is None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="No access to this establishment")
    if membership.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Requires admin role")
    return resolved


def _created_response(metadata: ApiKeyResponse, secret: str) -> ApiKeyCreatedResponse:
    return ApiKeyCreatedResponse(**metadata.model_dump(), secret=secret, key=secret)


def _raise_api_key_error(exc: ApiKeyError) -> NoReturn:
    code_to_status = {
        "api_key_not_found": status.HTTP_404_NOT_FOUND,
        "invalid_scope": 422,
        "api_key_revoked": status.HTTP_409_CONFLICT,
    }
    raise HTTPException(
        status_code=code_to_status.get(exc.code, status.HTTP_400_BAD_REQUEST),
        detail={"code": exc.code, "message": str(exc)},
    ) from exc


@router.get("/api-keys", response_model=list[ApiKeyResponse])
async def list_api_keys(
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str | None, Query()] = None,
) -> list[ApiKeyResponse]:
    """List tenant-scoped API key metadata."""
    resolved = await _require_admin(session, user, establishment_id)
    rows = await api_key_service.list_keys(session, establishment_id=resolved)
    return rows


@router.get("/api-keys/{api_key_id}", response_model=ApiKeyResponse)
async def get_api_key(
    api_key_id: str,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str | None, Query()] = None,
) -> ApiKeyResponse:
    """Get one API key metadata record."""
    resolved = await _require_admin(session, user, establishment_id)
    try:
        return await api_key_service.get_key(session, establishment_id=resolved, api_key_id=api_key_id)
    except ApiKeyError as exc:
        _raise_api_key_error(exc)


@router.post("/api-keys", response_model=ApiKeyCreatedResponse, status_code=status.HTTP_201_CREATED)
async def create_api_key(
    request: ApiKeyCreateRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str | None, Query()] = None,
) -> ApiKeyCreatedResponse:
    """Create an API key and return the secret exactly once."""
    resolved = await _require_admin(session, user, establishment_id or request.establishment_id)
    try:
        metadata, secret = await api_key_service.create_key(
            session,
            establishment_id=resolved,
            user=user,
            request=request,
        )
        await session.commit()
        return _created_response(metadata, secret)
    except ApiKeyError as exc:
        await session.rollback()
        _raise_api_key_error(exc)


@router.patch("/api-keys/{api_key_id}", response_model=ApiKeyResponse)
async def toggle_api_key(
    api_key_id: str,
    request: ApiKeyToggleRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str | None, Query()] = None,
) -> ApiKeyResponse:
    """Enable or disable an API key."""
    enabled = request.enabled if request.enabled is not None else request.is_active
    if enabled is None:
        raise HTTPException(
            status_code=422,
            detail="enabled is required",
        )
    resolved = await _require_admin(session, user, establishment_id)
    try:
        response = await api_key_service.toggle_key(
            session,
            establishment_id=resolved,
            api_key_id=api_key_id,
            enabled=enabled,
        )
        await session.commit()
        return response
    except ApiKeyError as exc:
        await session.rollback()
        _raise_api_key_error(exc)


@router.delete("/api-keys/{api_key_id}", response_model=ApiKeyMessageResponse)
async def revoke_api_key_delete(
    api_key_id: str,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str | None, Query()] = None,
) -> ApiKeyMessageResponse:
    """Revoke an API key."""
    return await revoke_api_key(api_key_id, session, user, establishment_id)


@router.post("/api-keys/{api_key_id}/revoke", response_model=ApiKeyMessageResponse)
async def revoke_api_key(
    api_key_id: str,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str | None, Query()] = None,
) -> ApiKeyMessageResponse:
    """Revoke an API key."""
    resolved = await _require_admin(session, user, establishment_id)
    try:
        await api_key_service.revoke_key(session, establishment_id=resolved, api_key_id=api_key_id)
        await session.commit()
        return ApiKeyMessageResponse(message="API key revoked")
    except ApiKeyError as exc:
        await session.rollback()
        _raise_api_key_error(exc)


@router.post("/api-keys/{api_key_id}/rotate", response_model=ApiKeyCreatedResponse)
async def rotate_api_key(
    api_key_id: str,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str | None, Query()] = None,
) -> ApiKeyCreatedResponse:
    """Rotate an API key and return the new secret exactly once."""
    resolved = await _require_admin(session, user, establishment_id)
    try:
        metadata, secret = await api_key_service.rotate_key(
            session,
            establishment_id=resolved,
            api_key_id=api_key_id,
        )
        await session.commit()
        return _created_response(metadata, secret)
    except ApiKeyError as exc:
        await session.rollback()
        _raise_api_key_error(exc)
