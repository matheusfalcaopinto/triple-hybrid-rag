"""Reports routes."""

from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import case, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.auth.deps import get_current_user
from control_plane.db.models.agent import Agent
from control_plane.db.models.call import Call
from control_plane.db.models.user import User
from control_plane.db.session import get_session
from control_plane.schemas.report import (
    AgentMetrics,
    AgentPerformanceReport,
    CallsReport,
    OperationalReport,
)
from control_plane.services.report_service import report_service

router = APIRouter()


def _assert_report_access(user: User, establishment_id: str) -> None:
    if user.is_superuser:
        return
    membership = next(
        (m for m in user.memberships if m.establishment_id == establishment_id),
        None,
    )
    if not membership:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No access to this establishment",
        )


@router.get("/agent-performance", response_model=AgentPerformanceReport)
async def get_agent_performance_report(
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str, Query()],
    days: Annotated[int, Query(ge=1, le=90)] = 30,
) -> AgentPerformanceReport:
    """Get agent performance report."""
    _assert_report_access(user, establishment_id)

    now = datetime.now(UTC)
    period_start = now - timedelta(days=days)

    # Get agents for this establishment
    agents_result = await session.execute(
        select(Agent).where(Agent.establishment_id == establishment_id)
    )
    agents = {a.id: a for a in agents_result.scalars().all()}

    # Get call metrics per agent
    metrics_result = await session.execute(
        select(
            Call.agent_id,
            func.count(Call.id).label("total_calls"),
            func.count(
                case((Call.status == "completed", 1))
            ).label("answered_calls"),
            func.avg(Call.duration_seconds).label("avg_duration"),
            func.avg(Call.sentiment_score).label("avg_sentiment"),
            func.sum(Call.duration_seconds).label("duration_sum"),
            func.count(Call.duration_seconds).label("duration_count"),
            func.sum(Call.sentiment_score).label("sentiment_sum"),
            func.count(Call.sentiment_score).label("sentiment_count"),
        )
        .where(
            Call.establishment_id == establishment_id,
            Call.started_at >= period_start,
            Call.started_at <= now,
            Call.agent_id.isnot(None),
        )
        .group_by(Call.agent_id)
    )
    metrics = metrics_result.all()

    agent_metrics: list[AgentMetrics] = []
    total_calls = 0
    answered_calls = 0
    avg_duration: float = 0
    avg_sentiment: float | None = None
    duration_sum = 0.0
    duration_count = 0
    sentiment_sum = 0.0
    sentiment_count = 0

    for m in metrics:
        agent = agents.get(m.agent_id)
        if not agent:
            continue

        agent_metrics.append(
            AgentMetrics(
                agent_id=m.agent_id,
                agent_name=agent.name,
                total_calls=m.total_calls or 0,
                answered_calls=m.answered_calls or 0,
                avg_duration_seconds=float(m.avg_duration or 0),
                avg_sentiment_score=float(m.avg_sentiment) if m.avg_sentiment is not None else None,
            )
        )
        total_calls += m.total_calls or 0
        answered_calls += m.answered_calls or 0
        if m.duration_count:
            duration_sum += float(m.duration_sum or 0)
            duration_count += int(m.duration_count)
        if m.sentiment_count:
            sentiment_sum += float(m.sentiment_sum or 0)
            sentiment_count += int(m.sentiment_count)

    if duration_count:
        avg_duration = duration_sum / duration_count
    if sentiment_count:
        avg_sentiment = sentiment_sum / sentiment_count

    return AgentPerformanceReport(
        period_start=period_start,
        period_end=now,
        agents=agent_metrics,
        totals={
            "total_calls": total_calls,
            "answered_calls": answered_calls,
            "avg_duration": avg_duration,
            "avg_sentiment": avg_sentiment,
        },
    )


@router.get("/calls", response_model=CallsReport)
async def get_calls_report(
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str, Query()],
    days: Annotated[int, Query(ge=1, le=90)] = 30,
) -> CallsReport:
    """Get calls report."""
    _assert_report_access(user, establishment_id)
    return await report_service.calls_report(
        session,
        establishment_id=establishment_id,
        days=days,
    )


@router.get("/operational", response_model=OperationalReport)
async def get_operational_report(
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str, Query()],
    days: Annotated[int, Query(ge=1, le=90)] = 30,
) -> dict[str, Any]:
    """Get operational aggregates by channel/provider/campaign/handoff/tool."""
    _assert_report_access(user, establishment_id)
    return await report_service.operational_analytics(
        session,
        establishment_id=establishment_id,
        days=days,
    )


@router.get("/calls.csv")
async def export_calls_csv(
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str, Query()],
    days: Annotated[int, Query(ge=1, le=90)] = 30,
    limit: Annotated[int, Query(ge=1, le=5000)] = 1000,
) -> Response:
    """Export bounded tenant-scoped calls as CSV."""
    _assert_report_access(user, establishment_id)
    body = await report_service.calls_csv(
        session,
        establishment_id=establishment_id,
        days=days,
        limit=limit,
    )
    filename = f"calls-{establishment_id[:12]}.csv"
    return Response(
        content=body,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
