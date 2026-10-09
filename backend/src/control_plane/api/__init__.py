"""API routers package."""

from control_plane.api.routers import (
    agents,
    auth,
    calls,
    campaigns,
    capabilities,
    dashboard,
    establishments,
    ingest,
    integrations,
    leads,
    reports,
    runtimes,
    simulations,
    users,
    webhooks,
)

__all__ = [
    "auth",
    "users",
    "establishments",
    "agents",
    "runtimes",
    "simulations",
    "calls",
    "leads",
    "campaigns",
    "capabilities",
    "dashboard",
    "reports",
    "integrations",
    "webhooks",
    "ingest",
]
