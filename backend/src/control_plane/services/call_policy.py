"""Call policy ownership resolution."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.db.models.agent import Agent, AgentVersion


class CallPolicyBindingError(RuntimeError):
    """Raised when a call's agent/version binding is not owned by its tenant."""


async def resolve_call_policy_version(
    session: AsyncSession,
    *,
    establishment_id: str,
    agent_id: str | None,
    agent_version_id: str | None,
) -> AgentVersion | None:
    """Resolve a historical call policy pin under the tenant/agent ownership graph."""
    if agent_version_id is not None:
        if agent_id is None:
            raise CallPolicyBindingError("call policy binding invalid")
        with session.no_autoflush:
            version = await session.scalar(
                select(AgentVersion)
                .join(Agent, AgentVersion.agent_id == Agent.id)
                .where(
                    AgentVersion.id == agent_version_id,
                    AgentVersion.agent_id == agent_id,
                    AgentVersion.status.in_(("published", "archived")),
                    Agent.establishment_id == establishment_id,
                )
            )
        if version is None:
            raise CallPolicyBindingError("call policy binding invalid")
        return version

    if agent_id is None:
        return None

    with session.no_autoflush:
        owned_agent = await session.scalar(
            select(Agent.id).where(
                Agent.id == agent_id,
                Agent.establishment_id == establishment_id,
            )
        )
    if owned_agent is None:
        raise CallPolicyBindingError("call policy binding invalid")
    return None
