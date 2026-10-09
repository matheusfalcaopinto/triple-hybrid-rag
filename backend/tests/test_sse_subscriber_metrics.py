"""SSE subscriber gauge regressions."""

from __future__ import annotations

import pytest

from control_plane.events.broker import EventBroker
from control_plane.observability.metrics import metrics


def _sample_value(body: str, metric: str, *, channel: str) -> float:
    prefix = f'{metric}{{channel="{channel}"}} '
    for line in body.splitlines():
        if line.startswith(prefix):
            return float(line.removeprefix(prefix))
    raise AssertionError(f"missing {prefix!r} in:\n{body}")


@pytest.fixture(autouse=True)
def reset_metrics() -> None:
    metrics.reset()


@pytest.mark.asyncio
async def test_sse_subscriber_gauge_counts_channel_across_tenants() -> None:
    broker = EventBroker()

    tenant_a_calls_1 = await broker.subscribe("tenant-a", "calls")
    tenant_a_calls_2 = await broker.subscribe("tenant-a", "calls")
    tenant_b_calls = await broker.subscribe("tenant-b", "calls")
    tenant_a_dashboard = await broker.subscribe("tenant-a", "dashboard")

    body = metrics.render_prometheus()
    assert _sample_value(body, "control_plane_sse_subscribers", channel="calls") == 3
    assert _sample_value(body, "control_plane_sse_subscribers", channel="dashboard") == 1

    await broker.unsubscribe("tenant-a", "calls", tenant_a_calls_1)
    body = metrics.render_prometheus()
    assert _sample_value(body, "control_plane_sse_subscribers", channel="calls") == 2

    await broker.unsubscribe("tenant-a", "calls", tenant_a_calls_1)
    body = metrics.render_prometheus()
    assert _sample_value(body, "control_plane_sse_subscribers", channel="calls") == 2

    await broker.unsubscribe("tenant-b", "calls", tenant_b_calls)
    body = metrics.render_prometheus()
    assert _sample_value(body, "control_plane_sse_subscribers", channel="calls") == 1
    assert _sample_value(body, "control_plane_sse_subscribers", channel="dashboard") == 1

    await broker.unsubscribe("tenant-a", "calls", tenant_a_calls_2)
    await broker.unsubscribe("tenant-a", "dashboard", tenant_a_dashboard)
    body = metrics.render_prometheus()
    assert _sample_value(body, "control_plane_sse_subscribers", channel="calls") == 0
    assert _sample_value(body, "control_plane_sse_subscribers", channel="dashboard") == 0


@pytest.mark.asyncio
async def test_broker_stop_resets_channel_gauges_before_restart() -> None:
    broker = EventBroker()
    await broker.subscribe("tenant-a", "calls")
    await broker.subscribe("tenant-b", "calls")
    await broker.subscribe("tenant-b", "agents")
    await broker.stop()
    assert broker.get_subscriber_count() == 0
    body = metrics.render_prometheus()
    assert _sample_value(body, "control_plane_sse_subscribers", channel="calls") == 0
    assert _sample_value(body, "control_plane_sse_subscribers", channel="agents") == 0
    await broker.stop()
    queue = await broker.subscribe("tenant-c", "calls")
    body = metrics.render_prometheus()
    assert _sample_value(body, "control_plane_sse_subscribers", channel="calls") == 1
    await broker.unsubscribe("tenant-c", "calls", queue)
