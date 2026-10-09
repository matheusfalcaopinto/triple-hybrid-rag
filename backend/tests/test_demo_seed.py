"""Demo seed package tests."""

from httpx import AsyncClient
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from control_plane.auth.jwt import verify_password
from control_plane.db.models import (
    Agent,
    AgentSimulation,
    AgentSimulationTurn,
    AgentVersion,
    ApiKey,
    Call,
    CallSummary,
    CallToolLog,
    Campaign,
    CampaignEnrollment,
    Establishment,
    EstablishmentCrmBinding,
    EstablishmentUser,
    HandoffRequest,
    IntegrationConnection,
    Lead,
    OperatorSession,
    PhoneNumber,
    Runtime,
    User,
    WhatsAppCallPermission,
)
from control_plane.db.session import ControlPlaneSession
from control_plane.demo.seed import (
    DEMO_LOGIN,
    DEMO_PASSWORD,
    DEMO_SIMULATION_ID,
    seed_demo_database,
)
from control_plane.services.report_service import report_service


async def _count(session: AsyncSession, model: type, establishment_id: str | None = None) -> int:
    statement = select(func.count()).select_from(model)
    if establishment_id is not None and hasattr(model, "establishment_id"):
        statement = statement.where(model.establishment_id == establishment_id)
    return int(await session.scalar(statement) or 0)


async def test_seed_demo_database_creates_login_ready_admin_user(
    db_session: AsyncSession,
) -> None:
    """Creates a login-ready admin user with the documented demo password."""
    result = await seed_demo_database(db_session)

    user = await db_session.scalar(select(User).where(User.email == DEMO_LOGIN))

    assert result.admin_email == DEMO_LOGIN
    assert user is not None
    assert verify_password(DEMO_PASSWORD, user.hashed_password)
    assert user.default_establishment_id == result.establishment_id


async def test_seeded_simulation_is_legacy_history_not_recovered_engine_state(
    db_session: AsyncSession,
) -> None:
    """Synthetic historic sessions must not gain fresh dispatch ownership."""
    await seed_demo_database(db_session)
    simulation = await db_session.get(AgentSimulation, DEMO_SIMULATION_ID)
    turn = await db_session.get(AgentSimulationTurn, "demo_sim_turn_01")
    assert simulation is not None and turn is not None
    assert simulation.execution_state == "legacy"
    assert simulation.client_request_key_hash is None
    assert simulation.owner_token is None
    assert simulation.next_turn_sequence == 2
    assert turn.operation_status == "succeeded"
    assert turn.sequence == 1
    assert turn.client_turn_key_hash is None
    assert turn.tool_results == [{"tool": "get_call_script", "success": True}]


async def test_seeded_legacy_simulation_history_remains_readable_through_api(
    client: AsyncClient, db_session: AsyncSession,
) -> None:
    seeded = await seed_demo_database(db_session)
    login = await client.post(
        "/api/v1/auth/login",
        json={"email": seeded.admin_email, "password": seeded.admin_password},
    )
    assert login.status_code == 200, login.text
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    path = f"/api/v1/agents/{seeded.agent_id}/simulations/{DEMO_SIMULATION_ID}"
    detail = await client.get(path, headers=headers)
    assert detail.status_code == 200, detail.text
    assert detail.json()["execution_state"] == "legacy"
    assert detail.json()["can_submit"] is False
    history = await client.get(f"{path}/turns", headers=headers)
    assert history.status_code == 200, history.text
    body = history.json()
    assert body["next_cursor"] is None
    assert len(body["items"]) == 1
    turn = body["items"][0]
    assert turn["sequence"] == 1
    assert turn["input_text"] == "Quero simular uma chamada para qualificar um lead solar."
    assert turn["response_text"].startswith("Perfeito.")
    assert turn["tool_results"][0]["tool_name"] == "get_call_script"
    assert turn["tool_results"][0]["result"]["success"] is True
    assert turn["can_submit"] is False


async def test_seeded_admin_and_operator_can_authenticate_through_api(
    client: AsyncClient, db_session: AsyncSession,
) -> None:
    seeded = await seed_demo_database(db_session)
    for email in (seeded.admin_email, seeded.operator_email):
        response = await client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": seeded.admin_password},
        )
        assert response.status_code == 200, response.text
        me = await client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {response.json()['access_token']}"},
        )
        assert me.status_code == 200, me.text
        assert me.json()["user"]["email"] == email


async def test_seed_demo_database_creates_published_agent_for_voice_smoke(
    db_session: AsyncSession,
) -> None:
    """Creates an active agent pinned to a published version."""
    result = await seed_demo_database(db_session)

    agent = await db_session.get(Agent, result.agent_id)
    version = await db_session.get(AgentVersion, result.agent_version_id)

    assert agent is not None
    assert agent.active_version_id == result.agent_version_id
    assert version is not None
    assert version.status == "published"
    assert version.tools_config["crm_lookup"]["enabled"] is True


async def test_seed_demo_database_is_idempotent_when_run_twice(
    db_session: AsyncSession,
) -> None:
    """Does not duplicate demo tenant rows when executed repeatedly."""
    first = await seed_demo_database(db_session)
    tracked_models = [
        Establishment,
        EstablishmentUser,
        Agent,
        AgentVersion,
        Runtime,
        PhoneNumber,
        Lead,
        Campaign,
        CampaignEnrollment,
        Call,
        CallSummary,
        CallToolLog,
        HandoffRequest,
        OperatorSession,
        WhatsAppCallPermission,
        EstablishmentCrmBinding,
        IntegrationConnection,
        AgentSimulation,
        ApiKey,
    ]
    before = {model.__name__: await _count(db_session, model, first.establishment_id) for model in tracked_models}

    second = await seed_demo_database(db_session)
    after = {model.__name__: await _count(db_session, model, second.establishment_id) for model in tracked_models}

    assert second.establishment_id == first.establishment_id
    assert after == before


async def test_seed_demo_database_is_idempotent_with_foreign_keys_enforced(
    test_engine: AsyncEngine,
) -> None:
    """Seeds demo FK references only after referenced rows exist."""
    async with test_engine.connect() as connection:
        # SQLite ignores this PRAGMA inside a transaction. Configure the driver
        # before the canonical explicit-BEGIN hook starts the seed transaction.
        raw_connection = await connection.get_raw_connection()
        driver = raw_connection.driver_connection
        cursor = await driver.execute("PRAGMA foreign_keys")
        original_foreign_keys = (await cursor.fetchone())[0]
        await cursor.close()
        cursor = await driver.execute("PRAGMA foreign_keys=ON")
        await cursor.close()
        try:
            async with ControlPlaneSession(bind=connection) as db_session:
                assert await db_session.scalar(text("PRAGMA foreign_keys")) == 1
                first = await seed_demo_database(db_session)
                second = await seed_demo_database(db_session)
                await db_session.flush()
                fk_violations = (
                    await db_session.execute(text("PRAGMA foreign_key_check"))
                ).all()
                assert second.establishment_id == first.establishment_id
                assert fk_violations == []
        finally:
            await connection.rollback()
            cursor = await driver.execute(f"PRAGMA foreign_keys={int(original_foreign_keys)}")
            await cursor.close()


async def test_seed_demo_database_creates_campaign_handoff_and_reportable_activity(
    db_session: AsyncSession,
) -> None:
    """Creates operational activity visible through reports."""
    result = await seed_demo_database(db_session)

    analytics = await report_service.operational_analytics(
        db_session,
        establishment_id=result.establishment_id,
        days=14,
    )

    assert analytics["by_provider"] == {"fake": 8, "meta": 2, "twilio": 8}
    assert analytics["by_channel"] == {"pstn": 12, "voice_simulation": 4, "whatsapp": 2}
    assert analytics["handoffs"] == {"claimed": 1, "queued": 1}
    assert {item["tool_name"] for item in analytics["tools"]} >= {
        "crm_lookup_customer",
        "crm_create_opportunity",
    }


async def test_seed_demo_database_stores_only_synthetic_non_secret_integration_data(
    db_session: AsyncSession,
) -> None:
    """Stores redacted demo integration data instead of plaintext credentials."""
    result = await seed_demo_database(db_session)

    connection = await db_session.scalar(
        select(IntegrationConnection).where(
            IntegrationConnection.establishment_id == result.establishment_id,
        )
    )
    api_key = await db_session.scalar(
        select(ApiKey).where(ApiKey.establishment_id == result.establishment_id)
    )

    assert connection is not None
    assert connection.auth_data == {"mode": "demo", "credential": "redacted"}
    assert connection.access_token_encrypted is None
    assert connection.refresh_token_encrypted is None
    assert api_key is not None
    assert api_key.key_hash == "demo-disabled-key-hash-not-a-secret"
    assert api_key.status == "disabled"
