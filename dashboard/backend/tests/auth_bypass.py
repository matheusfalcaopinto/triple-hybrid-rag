# pyright: reportAny=false, reportExplicitAny=false, reportUnusedParameter=false, reportUnusedCallResult=false

"""
Auth bypass helpers for test fixtures.

Use :func:`install_test_auth_overrides` inside a conftest fixture to replace
``get_current_user``, ``verify_tenant_access``, ``verify_tenant_owner``, and
``deny_tenant_access`` with no-op / denying versions on a FastAPI app's
``dependency_overrides``.

The override only activates when the environment variable ``RAG_TEST_MODE``
is set to ``"true"`` (case-insensitive).
"""

from __future__ import annotations

import os
from typing import Any

from triple_hybrid_rag.auth.models import AuthSession


def _is_test_mode() -> bool:
    return os.getenv("RAG_TEST_MODE", "").lower() == "true"


def make_test_session(
    *,
    session_id: str = "test-session-0001",
    user_id: str = "00000000-0000-0000-0000-000000000001",
    tenant_id: str | None = None,
    email: str = "test@example.com",
    is_admin: bool = False,
    roles: list[str] | None = None,
) -> AuthSession:
    """Build a mock :class:`AuthSession` for use in tests."""
    return AuthSession(
        session_id=session_id,
        user_id=user_id,
        tenant_id=tenant_id,
        email=email,
        is_admin=is_admin,
        roles=roles or [],
    )


def install_test_auth_overrides(
    app: Any,
    *,
    session_id: str = "test-session-0001",
    user_id: str = "00000000-0000-0000-0000-000000000001",
    tenant_id: str | None = None,
    email: str = "test@example.com",
    is_admin: bool = True,
    roles: list[str] | None = None,
) -> AuthSession:
    """Patch all auth dependencies on a FastAPI app instance via ``dependency_overrides``.

    Registers replacements for ``get_current_user``, ``verify_tenant_access``,
    ``verify_tenant_owner``, and ``deny_tenant_access`` so that tests do not
    need a live database.

    When ``RAG_TEST_MODE`` is not ``"true"`` this function is a no-op — the
    real dependencies are left untouched.

    Args:
        app: A FastAPI application instance (must have ``dependency_overrides``).
        session_id: Value for :attr:`AuthSession.session_id`.
        user_id: Value for :attr:`AuthSession.user_id`.
        tenant_id: Value for :attr:`AuthSession.tenant_id`.
        email: Value for :attr:`AuthSession.email`.
        is_admin: Value for :attr:`AuthSession.is_admin`.
        roles: Value for :attr:`AuthSession.roles`.

    Returns:
        The mock :class:`AuthSession` that will be injected.
    """
    if not _is_test_mode():
        return make_test_session(
            session_id=session_id,
            user_id=user_id,
            tenant_id=tenant_id,
            email=email,
            is_admin=is_admin,
            roles=roles,
        )

    mock_session = make_test_session(
        session_id=session_id,
        user_id=user_id,
        tenant_id=tenant_id,
        email=email,
        is_admin=is_admin,
        roles=roles,
    )

    from fastapi import HTTPException

    from dashboard.backend.auth_middleware import (
        deny_tenant_access as _deny_orig,
    )
    from dashboard.backend.auth_middleware import (
        get_current_user,
        verify_tenant_access,
        verify_tenant_owner,
    )

    async def _bypass(*args: Any, **kwargs: Any) -> AuthSession:
        return mock_session

    async def _deny(*args: Any, **kwargs: Any) -> None:
        raise HTTPException(status_code=403, detail="Access denied for testing")

    app.dependency_overrides[get_current_user] = _bypass
    app.dependency_overrides[verify_tenant_access] = _bypass
    app.dependency_overrides[verify_tenant_owner] = _bypass
    app.dependency_overrides[_deny_orig] = _deny

    return mock_session
