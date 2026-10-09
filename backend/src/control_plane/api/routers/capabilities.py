"""Capability registry routes."""

from typing import Annotated

from fastapi import APIRouter, Depends

from control_plane.auth.deps import get_current_user
from control_plane.db.models.user import User
from control_plane.services.capabilities import list_capabilities

router = APIRouter()


@router.get("/capabilities")
async def get_capabilities(
    user: Annotated[User, Depends(get_current_user)],
) -> dict[str, list[dict[str, str]]]:
    """Return the tenant-safe first-launch capability registry."""
    return {"items": list_capabilities()}
