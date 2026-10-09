"""Internal runtime tool execution routes."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.auth.deps import require_tool_gateway_bearer
from control_plane.db.session import get_session
from control_plane.schemas.tools import ToolExecutionRequest, ToolExecutionResponse
from control_plane.services.tool_gateway import ToolGatewayError, tool_gateway

router = APIRouter()


@router.post("/tools/execute", response_model=ToolExecutionResponse)
async def execute_runtime_tool(
    request: ToolExecutionRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    _: Annotated[None, Depends(require_tool_gateway_bearer)],
) -> ToolExecutionResponse:
    """Execute one call-scoped CRM/product tool for OpenCall."""
    try:
        response = await tool_gateway.execute(session, request)
        await session.commit()
        return response
    except ToolGatewayError as exc:
        await session.rollback()
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND if exc.code == "call_not_found" else status.HTTP_400_BAD_REQUEST,
            detail={"code": exc.code, "message": str(exc)},
        ) from exc
    except IntegrityError as exc:
        await session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "tool_audit_conflict", "message": "tool invocation conflicted"},
        ) from exc
