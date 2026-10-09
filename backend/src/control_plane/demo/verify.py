"""Compatibility verification wrapper for demo smoke-test scripts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.db.models import (
    Agent,
    AgentVersion,
    Call,
    Campaign,
    HandoffRequest,
    Lead,
    User,
    WhatsAppCallPermission,
)
from control_plane.demo.seed import (
    DEMO_AGENT_ID,
    DEMO_AGENT_VERSION_ID,
    DEMO_ESTABLISHMENT_ID,
)
from control_plane.demo.seed import (
    verify_demo_database as _verify_seeded_database,
)
from control_plane.services.report_service import report_service


@dataclass(frozen=True, slots=True)
class DemoVerifyResult:
    ok: bool
    checks: dict[str, bool]
    counts: dict[str, int]
    analytics: dict[str, Any]


async def verify_demo_database(session: AsyncSession) -> DemoVerifyResult:
    """Return the richer shape expected by existing demo verify scripts."""
    report = await _verify_seeded_database(session)
    analytics = await report_service.operational_analytics(
        session,
        establishment_id=DEMO_ESTABLISHMENT_ID,
        days=14,
    )
    counts = {
        "users": await _count(session, User),
        "leads": await _count(session, Lead),
        "calls": await _count(session, Call),
        "campaigns": await _count(session, Campaign),
        "handoffs": await _count(session, HandoffRequest),
        "whatsapp_permissions": await _count(session, WhatsAppCallPermission),
    }
    checks = dict(report["checks"])
    checks["agent_id_matches"] = await session.get(Agent, DEMO_AGENT_ID) is not None
    version = await session.get(AgentVersion, DEMO_AGENT_VERSION_ID)
    checks["agent_version_published"] = bool(version and version.status == "published")
    return DemoVerifyResult(
        ok=bool(report["ready"]) and all(checks.values()),
        checks=checks,
        counts=counts,
        analytics=analytics,
    )


async def _count(session: AsyncSession, model: type[Any]) -> int:
    statement = select(func.count()).select_from(model)
    if hasattr(model, "establishment_id"):
        statement = statement.where(model.establishment_id == DEMO_ESTABLISHMENT_ID)
    return int(await session.scalar(statement) or 0)
