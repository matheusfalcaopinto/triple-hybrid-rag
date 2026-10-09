"""Establishment metric response tests."""

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.auth.jwt import create_access_token
from control_plane.db.models.agent import Agent
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.user import EstablishmentUser, User


def _auth_headers(user_id: str) -> dict[str, str]:
    token = create_access_token(data={"sub": user_id}, expires_delta=None)
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.asyncio
async def test_establishment_get_returns_real_member_and_agent_counts(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    establishment = Establishment(id="est_metrics", name="Metrics Tenant")
    other_establishment = Establishment(id="est_metrics_other", name="Other Tenant")
    admin = User(
        id="metrics_admin",
        email="metrics-admin@example.com",
        hashed_password="hash",
        display_name="Metrics Admin",
        is_active=True,
        default_establishment_id=establishment.id,
    )
    member = User(
        id="metrics_member",
        email="metrics-member@example.com",
        hashed_password="hash",
        display_name="Metrics Member",
        is_active=True,
        default_establishment_id=establishment.id,
    )
    db_session.add_all(
        [
            establishment,
            other_establishment,
            admin,
            member,
            EstablishmentUser(
                id="metrics_admin_membership",
                establishment_id=establishment.id,
                user_id=admin.id,
                role="admin",
            ),
            EstablishmentUser(
                id="metrics_member_membership",
                establishment_id=establishment.id,
                user_id=member.id,
                role="viewer",
            ),
            Agent(
                id="metrics_agent_active",
                establishment_id=establishment.id,
                name="Active Agent",
                is_active=True,
            ),
            Agent(
                id="metrics_agent_inactive",
                establishment_id=establishment.id,
                name="Inactive Agent",
                is_active=False,
            ),
            Agent(
                id="metrics_agent_other",
                establishment_id=other_establishment.id,
                name="Other Agent",
                is_active=True,
            ),
        ]
    )
    await db_session.flush()

    response = await client.get(
        f"/api/v1/establishments/{establishment.id}",
        headers=_auth_headers(admin.id),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["member_count"] == 2
    assert body["agent_count"] == 2
    assert "monthly_cost" not in body


@pytest.mark.asyncio
async def test_establishment_list_returns_real_member_and_agent_counts(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    establishment = Establishment(id="est_metrics_list", name="Metrics List Tenant")
    other_establishment = Establishment(id="est_metrics_list_other", name="Other Tenant")
    admin = User(
        id="metrics_list_admin",
        email="metrics-list-admin@example.com",
        hashed_password="hash",
        display_name="Metrics List Admin",
        is_active=True,
        default_establishment_id=establishment.id,
    )
    db_session.add_all(
        [
            establishment,
            other_establishment,
            admin,
            EstablishmentUser(
                id="metrics_list_admin_membership",
                establishment_id=establishment.id,
                user_id=admin.id,
                role="admin",
            ),
            Agent(
                id="metrics_list_agent",
                establishment_id=establishment.id,
                name="List Agent",
                is_active=True,
            ),
            Agent(
                id="metrics_list_other_agent",
                establishment_id=other_establishment.id,
                name="Other Agent",
                is_active=True,
            ),
        ]
    )
    await db_session.flush()

    response = await client.get(
        "/api/v1/establishments",
        headers=_auth_headers(admin.id),
    )

    assert response.status_code == 200
    assert len(response.json()["items"]) == 1
    body = response.json()["items"][0]
    assert body["id"] == establishment.id
    assert body["name"] == establishment.name
    assert body["member_count"] == 1
    assert body["agent_count"] == 1
    assert "monthly_cost" not in body
