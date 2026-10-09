"""Runtime routes."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.auth.deps import RoleChecker, get_current_user
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.runtime import Runtime
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.db.session import get_session
from control_plane.schemas.runtime import (
    RuntimeAgentInfo,
    RuntimeCreateRequest,
    RuntimeResponse,
    RuntimeStatusResponse,
)
from control_plane.services.runtime_manager import runtime_manager, runtime_policy_issues

router = APIRouter()

# Role checkers
require_admin = RoleChecker(["admin"])
require_viewer = RoleChecker(["admin", "operator", "viewer"])


def _membership_for_establishment(
    user: User, establishment_id: str
) -> EstablishmentUser | None:
    return next(
        (m for m in user.memberships if str(m.establishment_id) == str(establishment_id)),
        None,
    )


def _require_runtime_role(user: User, runtime: Runtime, allowed_roles: set[str]) -> None:
    if user.is_superuser:
        return
    membership = _membership_for_establishment(user, runtime.establishment_id)
    if not membership:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No access to this runtime",
        )
    if membership.role not in allowed_roles:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Requires one of roles: {', '.join(sorted(allowed_roles))}",
        )


async def _get_runtime_or_404(session: AsyncSession, runtime_id: str) -> Runtime:
    result = await session.execute(select(Runtime).where(Runtime.id == runtime_id))
    runtime = result.scalar_one_or_none()
    if not runtime:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Runtime not found",
        )
    return runtime


def _require_governed_runtime(runtime: Runtime, *, stopping: bool = False) -> None:
    issues = runtime_policy_issues(runtime, stopping=stopping)
    if issues:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="; ".join(issues))


@router.get(
    "/establishments/{establishment_id}/runtime",
    response_model=RuntimeResponse | None,
)
async def get_establishment_runtime(
    establishment_id: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(require_viewer)],
) -> RuntimeResponse | None:
    """Get runtime for an establishment."""
    result = await session.execute(
        select(Runtime).where(Runtime.establishment_id == establishment_id)
    )
    runtime = result.scalar_one_or_none()

    if not runtime:
        return None

    return RuntimeResponse(
        id=runtime.id,
        establishment_id=runtime.establishment_id,
        status=runtime.status,
        container_name=runtime.container_name,
        container_id=runtime.container_id,
        image_tag=runtime.image_tag,
        host_port=runtime.host_port,
        base_url=runtime.base_url,
        created_at=runtime.created_at,
    )


@router.post(
    "/establishments/{establishment_id}/runtime",
    response_model=RuntimeResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_runtime(
    establishment_id: Annotated[str, Path()],
    request: RuntimeCreateRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(require_admin)],
) -> RuntimeResponse:
    """Create a platform-governed runtime for an existing establishment."""
    if not user.is_superuser:
        raise HTTPException(status_code=403, detail="Runtime provisioning requires platform admin")
    if await session.get(Establishment, establishment_id) is None:
        raise HTTPException(status_code=404, detail="Establishment not found")
    # Check if runtime already exists
    result = await session.execute(
        select(Runtime).where(Runtime.establishment_id == establishment_id)
    )
    existing = result.scalar_one_or_none()

    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Runtime already exists for this establishment",
        )

    # Create Docker container
    try:
        container_info = await runtime_manager.create_runtime(
            establishment_id=establishment_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=503, detail="Invalid platform runtime profile") from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create runtime",
        ) from exc

    # Store runtime record
    runtime = Runtime(
        id=container_info["id"],
        establishment_id=establishment_id,
        container_name=container_info["container_name"],
        container_id=container_info["container_id"],
        image_tag=container_info["image_tag"],
        host_port=container_info["host_port"],
        base_url=container_info["base_url"],
        status="created",
        env_config=None,
    )
    session.add(runtime)
    await session.flush()

    return RuntimeResponse(
        id=runtime.id,
        establishment_id=runtime.establishment_id,
        status=runtime.status,
        container_name=runtime.container_name,
        container_id=runtime.container_id,
        image_tag=runtime.image_tag,
        host_port=runtime.host_port,
        base_url=runtime.base_url,
        created_at=runtime.created_at,
    )


@router.post("/runtimes/{runtime_id}/start", response_model=RuntimeStatusResponse)
async def start_runtime(
    runtime_id: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> RuntimeStatusResponse:
    """Start a runtime."""
    runtime = await _get_runtime_or_404(session, runtime_id)
    _require_runtime_role(user, runtime, {"admin", "operator"})
    _require_governed_runtime(runtime)

    try:
        await runtime_manager.start_runtime(runtime.container_name)
        runtime.status = "starting"
        await session.flush()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to start runtime: {e}",
        )

    return RuntimeStatusResponse(
        id=runtime.id,
        status=runtime.status,
        ready=runtime.is_ready,
        ready_issues=runtime.ready_issues,
        last_checked_at=runtime.last_health_check_at,
    )


@router.post("/runtimes/{runtime_id}/stop", response_model=RuntimeStatusResponse)
async def stop_runtime(
    runtime_id: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> RuntimeStatusResponse:
    """Stop a runtime."""
    runtime = await _get_runtime_or_404(session, runtime_id)
    _require_runtime_role(user, runtime, {"admin", "operator"})
    _require_governed_runtime(runtime, stopping=True)

    try:
        await runtime_manager.stop_runtime(runtime.container_name)
        runtime.status = "stopping"
        runtime.is_ready = False
        await session.flush()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to stop runtime: {e}",
        )

    return RuntimeStatusResponse(
        id=runtime.id,
        status=runtime.status,
        ready=runtime.is_ready,
        ready_issues=runtime.ready_issues,
        last_checked_at=runtime.last_health_check_at,
    )


@router.post("/runtimes/{runtime_id}/restart", response_model=RuntimeStatusResponse)
async def restart_runtime(
    runtime_id: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> RuntimeStatusResponse:
    """Restart a runtime."""
    runtime = await _get_runtime_or_404(session, runtime_id)
    _require_runtime_role(user, runtime, {"admin", "operator"})
    _require_governed_runtime(runtime)

    try:
        await runtime_manager.restart_runtime(runtime.container_name)
        runtime.status = "starting"
        runtime.is_ready = False
        await session.flush()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to restart runtime: {e}",
        )

    return RuntimeStatusResponse(
        id=runtime.id,
        status=runtime.status,
        ready=runtime.is_ready,
        ready_issues=runtime.ready_issues,
        last_checked_at=runtime.last_health_check_at,
    )


@router.post("/runtimes/{runtime_id}/drain", response_model=RuntimeStatusResponse)
async def drain_runtime(
    runtime_id: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> RuntimeStatusResponse:
    """Drain a runtime (stop accepting new calls)."""
    runtime = await _get_runtime_or_404(session, runtime_id)
    _require_runtime_role(user, runtime, {"admin", "operator"})
    _require_governed_runtime(runtime)

    try:
        result = await runtime_manager.drain_runtime(runtime.base_url)
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Runtime did not acknowledge drain") from exc
    if not isinstance(result, dict) or result.get("success") is not True:
        raise HTTPException(status_code=502, detail="Runtime did not acknowledge drain")
    runtime.status = "draining"
    await session.flush()

    return RuntimeStatusResponse(
        id=runtime.id,
        status=runtime.status,
        ready=runtime.is_ready,
        ready_issues=runtime.ready_issues,
        last_checked_at=runtime.last_health_check_at,
    )


@router.post("/runtimes/{runtime_id}/resume", response_model=RuntimeStatusResponse)
async def resume_runtime(
    runtime_id: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> RuntimeStatusResponse:
    """Resume a drained runtime."""
    runtime = await _get_runtime_or_404(session, runtime_id)
    _require_runtime_role(user, runtime, {"admin", "operator"})
    _require_governed_runtime(runtime)

    try:
        result = await runtime_manager.resume_runtime(runtime.base_url)
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Runtime did not acknowledge resume") from exc
    if not isinstance(result, dict) or result.get("success") is not True:
        raise HTTPException(status_code=502, detail="Runtime did not acknowledge resume")
    runtime.status = "running"
    await session.flush()

    return RuntimeStatusResponse(
        id=runtime.id,
        status=runtime.status,
        ready=runtime.is_ready,
        ready_issues=runtime.ready_issues,
        last_checked_at=runtime.last_health_check_at,
    )


@router.get("/runtimes/{runtime_id}/status", response_model=RuntimeStatusResponse)
async def get_runtime_status(
    runtime_id: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> RuntimeStatusResponse:
    """Get runtime status."""
    runtime = await _get_runtime_or_404(session, runtime_id)
    _require_runtime_role(user, runtime, {"admin", "operator", "viewer"})
    _require_governed_runtime(runtime)

    # Get fresh status from container
    container_status = await runtime_manager.get_container_status(runtime.container_name)

    # Get health check
    health = await runtime_manager.check_runtime_health(runtime.base_url)

    # Get runtime info
    info = await runtime_manager.get_runtime_info(runtime.base_url)

    return RuntimeStatusResponse(
        id=runtime.id,
        status=container_status.get("status", runtime.status),
        ready=health.get("ready", False),
        ready_issues=health.get("issues"),
        last_checked_at=runtime.last_health_check_at,
        agent_info=RuntimeAgentInfo(**info) if info else None,
    )
