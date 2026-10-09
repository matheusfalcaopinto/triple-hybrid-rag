"""Runtime tenant isolation and control authorization tests."""

import pytest
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.api.routers import runtimes
from control_plane.db.models.runtime import Runtime
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.services.runtime_manager import RuntimeManager, settings


def _user(user_id: str, establishment_id: str, role: str) -> User:
    user = User(
        id=user_id,
        email=f"{user_id}@example.com",
        hashed_password="hash",
        display_name=user_id,
        is_active=True,
        is_superuser=False,
    )
    user.memberships = [
        EstablishmentUser(
            id=f"member_{user_id}",
            user_id=user_id,
            establishment_id=establishment_id,
            role=role,
        )
    ]
    return user


def _runtime(runtime_id: str, establishment_id: str) -> Runtime:
    return Runtime(
        id=runtime_id,
        establishment_id=establishment_id,
        container_name=f"agent_rt_{establishment_id}",
        container_id=f"container_{runtime_id}",
        image_tag=settings.runtime_image,
        host_port=18001,
        base_url="http://127.0.0.1:18001",
        status="created",
    )


@pytest.mark.asyncio
async def test_runtime_action_rejects_cross_establishment_user(
    db_session: AsyncSession,
) -> None:
    runtime = _runtime("rt_a", "est_a")
    db_session.add(runtime)
    await db_session.flush()

    with pytest.raises(HTTPException) as exc_info:
        await runtimes.start_runtime("rt_a", db_session, _user("user_b", "est_b", "operator"))

    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_runtime_action_rejects_viewer_role(db_session: AsyncSession) -> None:
    runtime = _runtime("rt_b", "est_a")
    db_session.add(runtime)
    await db_session.flush()

    with pytest.raises(HTTPException) as exc_info:
        await runtimes.start_runtime("rt_b", db_session, _user("user_a", "est_a", "viewer"))

    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_runtime_action_allows_same_establishment_operator(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _runtime("rt_c", "est_a")
    db_session.add(runtime)
    await db_session.flush()

    async def fake_start_runtime(container_name: str) -> dict[str, str]:
        assert container_name == "agent_rt_est_a"
        return {"status": "starting", "container_id": "container_rt_c"}

    monkeypatch.setattr(runtimes.runtime_manager, "start_runtime", fake_start_runtime)

    response = await runtimes.start_runtime("rt_c", db_session, _user("user_a", "est_a", "operator"))

    assert response.id == "rt_c"
    assert response.status == "starting"


def test_runtime_control_headers_include_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "runtime_service_bearer_token", "runtime-secret")

    assert RuntimeManager()._control_headers() == {
        "Authorization": "Bearer runtime-secret",
    }
