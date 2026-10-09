"""Product API key authentication dependencies."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.db.session import get_session
from control_plane.services.api_key_service import (
    ApiKeyError,
    AuthenticatedApiKey,
    api_key_service,
)


def require_api_key_scope(required_scope: str) -> Callable[..., object]:
    """Return a FastAPI dependency for one product API key scope."""

    async def dependency(
        session: Annotated[AsyncSession, Depends(get_session)],
        authorization: Annotated[str | None, Header(alias="Authorization")] = None,
        x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    ) -> AuthenticatedApiKey:
        secret = _extract_secret(authorization=authorization, x_api_key=x_api_key)
        if secret is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={"code": "api_key_required", "message": "API key is required"},
            )
        try:
            return await api_key_service.authenticate(
                session,
                secret=secret,
                required_scope=required_scope,
            )
        except ApiKeyError as exc:
            raise _api_key_http_error(exc) from exc

    return dependency


def _extract_secret(*, authorization: str | None, x_api_key: str | None) -> str | None:
    if x_api_key:
        return x_api_key.strip()
    if not authorization:
        return None
    scheme, _, token = authorization.strip().partition(" ")
    if scheme.lower() != "bearer" or not token:
        return None
    return token.strip()


def _api_key_http_error(exc: ApiKeyError) -> HTTPException:
    code_to_status = {
        "api_key_invalid": status.HTTP_401_UNAUTHORIZED,
        "api_key_inactive": status.HTTP_401_UNAUTHORIZED,
        "api_key_expired": status.HTTP_401_UNAUTHORIZED,
        "api_key_scope_forbidden": status.HTTP_403_FORBIDDEN,
        "rate_limit_exceeded": status.HTTP_429_TOO_MANY_REQUESTS,
        "rate_limit_unavailable": status.HTTP_503_SERVICE_UNAVAILABLE,
    }
    return HTTPException(
        status_code=code_to_status.get(exc.code, status.HTTP_401_UNAUTHORIZED),
        detail={"code": exc.code, "message": str(exc)},
    )
