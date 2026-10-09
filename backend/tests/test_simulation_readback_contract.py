"""Authenticated simulator readback contracts, without an engine or tool dispatch."""

from dataclasses import dataclass

import pytest
import pytest_asyncio
from httpx import AsyncClient
from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.db.models import AgentSimulation, AgentSimulationTurn, Call
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.demo.seed import (
    DEMO_AGENT_ID,
    DEMO_AGENT_VERSION_ID,
    DEMO_ESTABLISHMENT_ID,
    DEMO_OPERATOR_USER_ID,
    DEMO_SIMULATION_ID,
    seed_demo_database,
)


@dataclass(frozen=True)
class ReadbackFixture:
    headers: dict[str, str]
    detail_url: str


@pytest_asyncio.fixture
async def readback(
    client: AsyncClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch,
) -> ReadbackFixture:
    seeded = await seed_demo_database(db_session)
    await db_session.commit()
    login = await client.post(
        "/api/v1/auth/login",
        json={"email": seeded.operator_email, "password": seeded.admin_password},
    )
    assert login.status_code == 200, login.text

    def unexpected_dispatch() -> None:
        pytest.fail("History must not construct or invoke an engine client")

    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client", unexpected_dispatch,
    )
    return ReadbackFixture(
        headers={"Authorization": f"Bearer {login.json()['access_token']}"},
        detail_url=f"/api/v1/agents/{seeded.agent_id}/simulations/{DEMO_SIMULATION_ID}",
    )


async def test_readback_status_and_history_links_resolve(
    client: AsyncClient, readback: ReadbackFixture,
) -> None:
    detail = await client.get(readback.detail_url, headers=readback.headers)
    assert detail.status_code == 200, detail.text
    body = detail.json()
    assert body["can_submit"] is False
    assert body["pinned_version"] == DEMO_AGENT_VERSION_ID
    for field in ("status_url", "history_url"):
        assert isinstance(body[field], str) and body[field].startswith("/api/v1/")
        result = await client.get(body[field], headers=readback.headers)
        assert result.status_code == 200, result.text
    history = await client.get(body["history_url"], headers=readback.headers)
    turn = history.json()["items"][0]
    assert isinstance(turn["status_url"], str) and turn["status_url"].startswith("/api/v1/")
    status_response = await client.get(turn["status_url"], headers=readback.headers)
    assert status_response.status_code == 200, status_response.text


async def test_legacy_tool_readback_does_not_invent_audit_identity(
    client: AsyncClient, readback: ReadbackFixture,
) -> None:
    response = await client.get(f"{readback.detail_url}/turns", headers=readback.headers)
    assert response.status_code == 200, response.text
    turn = response.json()["items"][0]
    assert turn["tool_results"][0]["audit_id"] is None
    assert turn["redacted_tool_outcomes"] == turn["tool_results"]
    assert turn["tool_results"][0]["result"]["success"] is True
    for key in ("owner_token", "request_hash", "client_turn_key_hash", "tool_manifest"):
        assert key not in turn


async def test_history_redacts_nested_tool_payloads_including_lists(
    client: AsyncClient, db_session: AsyncSession, readback: ReadbackFixture,
) -> None:
    turn = await db_session.get(AgentSimulationTurn, "demo_sim_turn_01")
    assert turn is not None
    turn.tool_results = [{
        "tool_name": "crm_lookup_customer",
        "outcome": "success",
        "audit_id": None,
        "result": {
            "success": True,
            "token": "synthetic-secret-top-level",
            "customer": {"email": "synthetic-private@example.test"},
            "items": [{"phone": "synthetic-private-phone", "label": "safe label"}],
        },
    }]
    await db_session.commit()
    response = await client.get(f"{readback.detail_url}/turns", headers=readback.headers)
    assert response.status_code == 200, response.text
    for private in (
        "synthetic-secret-top-level", "synthetic-private@example.test", "synthetic-private-phone",
    ):
        assert private not in response.text
    outcome = response.json()["items"][0]["redacted_tool_outcomes"][0]
    assert outcome["result"]["success"] is True
    assert outcome["result"]["items"][0]["label"] == "safe label"


async def test_history_cursor_is_ordered_and_bound_to_its_simulation(
    client: AsyncClient, db_session: AsyncSession, readback: ReadbackFixture,
) -> None:
    for sequence in (3, 2):
        db_session.add(AgentSimulationTurn(
            id=f"history_turn_{sequence}", simulation_id=DEMO_SIMULATION_ID,
            role="user", input_text=f"input {sequence}", response_text=f"reply {sequence}",
            trace_id=f"history_trace_{sequence}", sequence=sequence,
        ))
    db_session.add(Call(
        id="history_other_call", establishment_id=DEMO_ESTABLISHMENT_ID,
        agent_id=DEMO_AGENT_ID, agent_version_id=DEMO_AGENT_VERSION_ID,
        provider="fake", channel="voice_simulation", direction="inbound",
        from_e164="+15550000001", to_e164="+15550000002", status="completed",
    ))
    await db_session.flush()
    db_session.add(AgentSimulation(
        id="history_other_simulation", establishment_id=DEMO_ESTABLISHMENT_ID,
        agent_id=DEMO_AGENT_ID, agent_version_id=DEMO_AGENT_VERSION_ID,
        call_id="history_other_call", prompt_snapshot="history only",
        model_config_snapshot={}, tools_config_snapshot={}, execution_state="legacy",
    ))
    await db_session.commit()
    first = await client.get(
        f"{readback.detail_url}/turns", headers=readback.headers, params={"limit": 2},
    )
    assert first.status_code == 200, first.text
    body = first.json()
    assert [turn["sequence"] for turn in body["items"]] == [1, 2]
    assert body["next_cursor"]
    next_page = await client.get(
        f"{readback.detail_url}/turns", headers=readback.headers,
        params={"limit": 2, "cursor": body["next_cursor"]},
    )
    assert next_page.status_code == 200, next_page.text
    assert [turn["sequence"] for turn in next_page.json()["items"]] == [3]
    assert next_page.json()["next_cursor"] is None
    foreign = await client.get(
        f"/api/v1/agents/{DEMO_AGENT_ID}/simulations/history_other_simulation/turns",
        headers=readback.headers, params={"cursor": body["next_cursor"]},
    )
    assert foreign.status_code == 422, foreign.text


@pytest.mark.parametrize("query", [{"limit": 0}, {"limit": 101}, {"cursor": "invalid"}])
async def test_history_rejects_invalid_paging(
    client: AsyncClient, readback: ReadbackFixture, query: dict[str, str | int],
) -> None:
    response = await client.get(
        f"{readback.detail_url}/turns", headers=readback.headers, params=query,
    )
    assert response.status_code == 422, response.text


@pytest.mark.parametrize("revocation", ["membership", "inactive"])
async def test_readback_rechecks_authority_with_an_existing_auth_token(
    client: AsyncClient, db_session: AsyncSession, readback: ReadbackFixture, revocation: str,
) -> None:
    before = await client.get(readback.detail_url, headers=readback.headers)
    assert before.status_code == 200, before.text
    if revocation == "membership":
        await db_session.execute(delete(EstablishmentUser).where(
            EstablishmentUser.user_id == DEMO_OPERATOR_USER_ID,
            EstablishmentUser.establishment_id == DEMO_ESTABLISHMENT_ID,
        ))
    else:
        await db_session.execute(update(User).where(User.id == DEMO_OPERATOR_USER_ID).values(
            is_active=False,
        ))
    await db_session.commit()
    for suffix in ("", "/turns"):
        response = await client.get(f"{readback.detail_url}{suffix}", headers=readback.headers)
        assert response.status_code == 403, response.text


async def test_readback_denies_wrong_agent_and_missing_authentication(
    client: AsyncClient, readback: ReadbackFixture,
) -> None:
    wrong_agent = readback.detail_url.replace(DEMO_AGENT_ID, "foreign_agent")
    for suffix in ("", "/turns"):
        wrong = await client.get(f"{wrong_agent}{suffix}", headers=readback.headers)
        assert wrong.status_code == 404, wrong.text
        anonymous = await client.get(f"{readback.detail_url}{suffix}")
        assert anonymous.status_code == 401, anonymous.text
