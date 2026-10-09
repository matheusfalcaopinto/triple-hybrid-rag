"""Agent version routes must enforce the same tenant/admin boundary as agents."""

import pytest
import pytest_asyncio
from httpx import AsyncClient, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.auth.jwt import create_access_token
from control_plane.db.models.agent import Agent, AgentVersion
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.user import EstablishmentUser, User


@pytest_asyncio.fixture
async def agent_versions(db_session: AsyncSession) -> dict[str, dict[str, str]]:
    db_session.add_all(
        [
            Establishment(id="est_owner", name="Owner"),
            Establishment(id="est_other", name="Other"),
        ]
    )
    await db_session.flush()
    headers = {}
    for name, tenant, role in (
        ("admin", "est_owner", "admin"),
        ("operator", "est_owner", "operator"),
        ("viewer", "est_owner", "viewer"),
        ("foreign_admin", "est_other", "admin"),
        ("foreign_viewer", "est_other", "viewer"),
        ("unaffiliated", None, None),
        ("superuser", None, None),
    ):
        user = User(
            id=f"user_{name}",
            email=f"{name}@example.com",
            hashed_password="unused",
            display_name=name,
            is_active=True,
            is_superuser=name == "superuser",
        )
        db_session.add(user)
        await db_session.flush()
        if tenant:
            db_session.add(
                EstablishmentUser(
                    id=f"membership_{name}",
                    user_id=user.id,
                    establishment_id=tenant,
                    role=role,
                )
            )
        token = create_access_token(data={"sub": user.id})
        headers[name] = {"Authorization": f"Bearer {token}"}
    agent = Agent(id="agent_owner", establishment_id="est_owner", name="Private Agent")
    db_session.add(agent)
    await db_session.flush()
    db_session.add_all(
        [
            AgentVersion(
                id=f"version_{status}",
                agent_id=agent.id,
                name=status,
                status=status,
                prompt=f"Private {status} prompt",
                model_config={},
                tools_config={},
            )
            for status in ("draft", "published", "archived")
        ]
    )
    await db_session.flush()
    agent.active_version_id = "version_published"
    await db_session.commit()
    return headers


async def _version_state(session: AsyncSession) -> tuple[str | None, list[tuple[str, str]]]:
    session.expire_all()
    active = await session.scalar(select(Agent.active_version_id).where(Agent.id == "agent_owner"))
    versions = await session.execute(
        select(AgentVersion.id, AgentVersion.status).order_by(AgentVersion.id)
    )
    return active, [(row.id, row.status) for row in versions]


@pytest.mark.asyncio
@pytest.mark.parametrize("actor", ["foreign_admin", "foreign_viewer", "unaffiliated"])
@pytest.mark.parametrize("suffix", ["", "/versions"])
async def test_agent_and_version_reads_reject_other_tenants(
    client: AsyncClient,
    agent_versions: dict[str, dict[str, str]],
    actor: str,
    suffix: str,
) -> None:
    response = await client.get(
        f"/api/v1/agents/agent_owner{suffix}?establishment_id=est_other",
        headers=agent_versions[actor],
    )
    assert response.status_code == 403
    assert "Private" not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("actor", ["admin", "operator", "viewer", "superuser"])
async def test_agent_versions_allow_authorized_readers(
    client: AsyncClient,
    agent_versions: dict[str, dict[str, str]],
    actor: str,
) -> None:
    response = await client.get(
        "/api/v1/agents/agent_owner/versions",
        headers=agent_versions[actor],
    )
    assert response.status_code == 200
    assert {version["id"] for version in response.json()} == {
        "version_draft",
        "version_published",
        "version_archived",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "actor",
    [
        "operator",
        "viewer",
        "foreign_admin",
        "foreign_viewer",
        "unaffiliated",
    ],
)
@pytest.mark.parametrize("action", ["update", "create", "publish", "rollback"])
async def test_agent_version_mutations_require_admin_of_resource_tenant(
    client: AsyncClient,
    db_session: AsyncSession,
    agent_versions: dict[str, dict[str, str]],
    actor: str,
    action: str,
) -> None:
    before = await _version_state(db_session)
    response = await _mutate(client, agent_versions[actor], action)
    assert response.status_code == 403
    assert await _version_state(db_session) == before
    assert await db_session.scalar(select(Agent.name)) == "Private Agent"


async def _mutate(client: AsyncClient, headers: dict[str, str], action: str) -> Response:
    base = "/api/v1/agents/agent_owner"
    query = "?establishment_id=est_other"
    if action == "update":
        return await client.patch(base + query, json={"name": "Changed"}, headers=headers)
    if action == "create":
        return await client.post(
            base + "/versions" + query,
            json={"name": "new", "prompt": "New private prompt"},
            headers=headers,
        )
    version = "version_draft" if action == "publish" else "version_archived"
    return await client.post(base + f"/versions/{version}/{action}" + query, headers=headers)


@pytest.mark.asyncio
@pytest.mark.parametrize("actor", ["admin", "superuser"])
@pytest.mark.parametrize("action", ["update", "create", "publish", "rollback"])
async def test_agent_version_mutations_preserve_authorized_behavior(
    client: AsyncClient,
    agent_versions: dict[str, dict[str, str]],
    actor: str,
    action: str,
) -> None:
    response = await _mutate(client, agent_versions[actor], action)
    assert response.status_code == (201 if action == "create" else 200), response.text
    if action in {"publish", "rollback"}:
        expected = "version_draft" if action == "publish" else "version_archived"
        assert response.json()["active_version_id"] == expected


@pytest.mark.asyncio
async def test_agent_versions_require_authentication_and_existing_agent(
    client: AsyncClient,
    agent_versions: dict[str, dict[str, str]],
) -> None:
    assert (await client.get("/api/v1/agents/agent_owner/versions")).status_code == 401
    for action in ("update", "create", "publish", "rollback"):
        assert (await _mutate(client, {}, action)).status_code == 401
    missing = await client.get(
        "/api/v1/agents/missing/versions",
        headers=agent_versions["admin"],
    )
    assert missing.status_code == 404


@pytest.mark.asyncio
async def test_agent_rollback_archives_displaced_version(
    client: AsyncClient,
    db_session: AsyncSession,
    agent_versions: dict[str, dict[str, str]],
) -> None:
    response = await _mutate(client, agent_versions["admin"], "rollback")
    assert response.status_code == 200
    assert await _version_state(db_session) == (
        "version_archived",
        [
            ("version_archived", "published"),
            ("version_draft", "draft"),
            ("version_published", "archived"),
        ],
    )
    repeated = await _mutate(client, agent_versions["admin"], "rollback")
    assert repeated.status_code == 200
    assert (await _version_state(db_session))[1][0] == ("version_archived", "published")


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["publish", "rollback"])
async def test_agent_mutation_cannot_target_a_version_of_another_agent(
    client: AsyncClient,
    db_session: AsyncSession,
    agent_versions: dict[str, dict[str, str]],
    action: str,
) -> None:
    db_session.add(Agent(id="agent_other", establishment_id="est_other", name="Other"))
    await db_session.flush()
    db_session.add(
        AgentVersion(
            id="foreign_version",
            agent_id="agent_other",
            name="Foreign version",
            status="draft" if action == "publish" else "archived",
            prompt="Other tenant",
            model_config={},
            tools_config={},
        )
    )
    await db_session.flush()
    before = await _version_state(db_session)
    response = await client.post(
        f"/api/v1/agents/agent_owner/versions/foreign_version/{action}",
        headers=agent_versions["admin"],
    )
    assert response.status_code == 404
    assert await _version_state(db_session) == before


@pytest.mark.asyncio
async def test_agent_publish_does_not_archive_foreign_active_pointer(
    client: AsyncClient,
    db_session: AsyncSession,
    agent_versions: dict[str, dict[str, str]],
) -> None:
    db_session.add(Agent(id="agent_other", establishment_id="est_other", name="Other"))
    await db_session.flush()
    db_session.add(
        AgentVersion(
            id="foreign_active",
            agent_id="agent_other",
            name="Foreign active",
            status="published",
            prompt="Other tenant active prompt",
            model_config={},
            tools_config={},
        )
    )
    await db_session.flush()
    owner_agent = await db_session.get(Agent, "agent_owner")
    assert owner_agent is not None
    owner_agent.active_version_id = "foreign_active"
    await db_session.commit()

    response = await client.post(
        "/api/v1/agents/agent_owner/versions/version_draft/publish",
        headers=agent_versions["admin"],
    )
    assert response.status_code == 200, response.text

    db_session.expire_all()
    foreign_status = await db_session.scalar(
        select(AgentVersion.status).where(AgentVersion.id == "foreign_active")
    )
    assert foreign_status == "published"
