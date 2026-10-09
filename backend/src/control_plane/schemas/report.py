"""Report and dashboard schemas."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel


class KPIValue(BaseModel):
    """KPI value with optional trend."""

    value: float | int
    change: float | None = None  # Percentage change from previous period
    trend: str | None = None  # up, down, stable


class DashboardKPIs(BaseModel):
    """Dashboard KPIs response."""

    total_calls: KPIValue
    active_calls: KPIValue
    avg_call_duration: KPIValue
    calls_per_day: KPIValue
    conversion_rate: KPIValue | None = None
    sentiment_score: KPIValue | None = None
    period_start: datetime
    period_end: datetime


class CallVolumePoint(BaseModel):
    """UTC call-volume bucket for dashboard charts.

    ``timestamp`` is the inclusive UTC bucket start. The ``24h`` range returns 24
    hourly buckets ending at the current UTC hour; ``7d`` and ``30d`` return
    daily buckets ending at the current UTC day.
    """

    timestamp: datetime
    value: int


CallVolumeRange = Literal["24h", "7d", "30d"]


class AgentMetrics(BaseModel):
    """Agent performance metrics."""

    agent_id: str
    agent_name: str
    total_calls: int
    answered_calls: int
    avg_duration_seconds: float
    avg_sentiment_score: float | None = None
    conversion_rate: float | None = None


class AgentPerformanceReport(BaseModel):
    """Agent performance report."""

    period_start: datetime
    period_end: datetime
    agents: list[AgentMetrics]
    totals: dict[str, Any]


class CallsReport(BaseModel):
    """Calls report."""

    period_start: datetime
    period_end: datetime
    total_calls: int
    inbound_calls: int
    outbound_calls: int
    answered_calls: int
    missed_calls: int
    avg_duration_seconds: float
    by_status: dict[str, int]
    by_day: list["CallsByDayBucket"]


class CallsByDayBucket(BaseModel):
    """UTC daily bucket intersecting the rolling calls-report window.

    The first and current-day buckets may be partial because ``days`` is a
    rolling ``[now - days, now]`` interval, not a calendar-day range.
    """

    date: datetime
    total_calls: int
    answered_calls: int
    missed_calls: int
    avg_duration_seconds: float


class OperationalToolStats(BaseModel):
    """Per-tool operational aggregate."""

    tool_name: str
    total: int
    failed: int
    avg_duration_ms: float


class OperationalReport(BaseModel):
    """Tenant-scoped operational aggregates for a bounded reporting window."""

    period_start: datetime
    period_end: datetime
    total_calls: int
    completed_calls: int
    failed_calls: int
    by_status: dict[str, int]
    by_channel: dict[str, int]
    by_provider: dict[str, int]
    by_campaign: dict[str, int]
    handoffs: dict[str, int]
    tools: list[OperationalToolStats]
