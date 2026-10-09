"""First-launch capability registry tests."""

from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from httpx import AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.api.routers.integrations import connect_integration
from control_plane.auth.deps import get_current_user
from control_plane.db.models.integration import Integration, IntegrationConnection
from control_plane.schemas.integration import IntegrationConnectRequest
from control_plane.services.integration_service import integration_service


@pytest.mark.asyncio
async def test_capabilities_endpoint_is_authenticated(client: AsyncClient) -> None:
    response = await client.get("/api/v1/capabilities")

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_capabilities_endpoint_lists_launch_states(client: AsyncClient, test_app) -> None:
    async def current_user():
        return SimpleNamespace(id="user_1", is_active=True)

    test_app.dependency_overrides[get_current_user] = current_user

    response = await client.get("/api/v1/capabilities")

    assert response.status_code == 200
    capabilities = {item["key"]: item for item in response.json()["items"]}
    assert capabilities["twilio.voice.inbound"]["state"] == "candidate"
    assert capabilities["crm.customer_lookup"]["state"] == "candidate"
    assert capabilities["knowledge.textual_lookup"]["state"] == "candidate"
    assert capabilities["handoff.live_transfer"]["state"] == "candidate"
    assert capabilities["handoff.browser_webrtc"]["state"] == "candidate"
    assert capabilities["handoff.channel_fallback"]["state"] == "candidate"
    assert capabilities["campaigns.dialer"]["state"] == "candidate"
    assert capabilities["twilio.whatsapp_calling.outbound"]["state"] == "candidate"
    assert capabilities["meta.whatsapp_calling.inbound"]["state"] == "candidate"
    assert capabilities["meta.whatsapp_calling.outbound"]["state"] == "candidate"
    assert capabilities["crm.runtime_tools.write"]["state"] == "candidate"
    assert capabilities["simulations.text"]["state"] == "candidate"
    assert capabilities["simulations.voice_webrtc"]["state"] == "candidate"
    assert capabilities["product.api_keys"]["state"] == "candidate"
    assert capabilities["reports.operational"]["state"] == "candidate"
    assert capabilities["mcp.external"]["state"] == "unavailable"


@pytest.mark.asyncio
async def test_integration_connect_is_unavailable_without_creating_connection(
    db_session: AsyncSession,
) -> None:
    db_session.add(
        Integration(
            id="integration_email",
            type="email",
            name="Email",
            category="messaging",
            auth_type="api_key",
            is_active=True,
        )
    )
    await db_session.flush()

    before = await db_session.scalar(select(func.count()).select_from(IntegrationConnection))

    with pytest.raises(HTTPException) as exc_info:
        await connect_integration(
            "est_1",
            IntegrationConnectRequest(type="email", display_name="Email", auth={}),
            db_session,
            SimpleNamespace(id="user_1"),
        )

    after = await db_session.scalar(select(func.count()).select_from(IntegrationConnection))
    assert before == after == 0
    assert exc_info.value.status_code == 501
    assert exc_info.value.detail["code"] == "capability_unavailable"
    assert exc_info.value.detail["capability"] == "integrations.email"


@pytest.mark.asyncio
async def test_integration_tool_execution_does_not_return_fake_success(
    db_session: AsyncSession,
) -> None:
    result = await integration_service.execute_tool(
        db_session,
        establishment_id="est_1",
        tool_name="send_email",
        arguments={"to": "customer@example.com"},
    )

    assert result["ok"] is False
    assert result["code"] == "capability_unavailable"
    assert result["capability"] == "integrations.email"
