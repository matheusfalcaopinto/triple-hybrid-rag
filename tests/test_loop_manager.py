"""Tests for the Continuous Loop Manager."""

from __future__ import annotations

import asyncio

import pytest

from triple_hybrid_rag.core.loop_manager import LoopManager


@pytest.mark.asyncio
async def test_add_task_and_start_stop():
    """Basic: register a task, start, verify it runs, stop."""
    results: list[str] = []

    async def my_task() -> None:
        results.append("ran")

    manager = LoopManager()
    manager.add_task("test", my_task, interval=0.01)

    assert not manager.is_running()
    await manager.start()
    assert manager.is_running()

    await asyncio.sleep(0.06)

    await manager.stop()
    assert not manager.is_running()
    assert len(results) >= 1


@pytest.mark.asyncio
async def test_graceful_shutdown_inflight_completes():
    """In-flight task completes before stop() returns."""
    inflight_complete = False

    async def slow_task() -> None:
        nonlocal inflight_complete
        await asyncio.sleep(0.1)
        inflight_complete = True

    manager = LoopManager()
    manager.add_task("slow", slow_task, interval=0.01)

    await manager.start()
    await asyncio.sleep(0.02)
    await manager.stop()

    assert inflight_complete, "In-flight task did not complete before stop returned"


@pytest.mark.asyncio
async def test_task_scheduling_multiple_tasks():
    """Multiple tasks with different intervals run correctly."""
    order: list[str] = []

    async def fast() -> None:
        order.append("fast")

    async def slow() -> None:
        order.append("slow")

    manager = LoopManager()
    manager.add_task("fast", fast, interval=0.01)
    manager.add_task("slow", slow, interval=0.02)

    await manager.start()
    await asyncio.sleep(0.06)
    await manager.stop()

    assert "fast" in order
    assert "slow" in order


@pytest.mark.asyncio
async def test_health_check():
    """Health check returns expected structure and tracks successes."""

    async def my_task() -> None:
        await asyncio.sleep(0.01)

    manager = LoopManager()
    manager.add_task("alice", my_task, interval=0.01)

    health = manager.health_check()
    assert health["running"] is False
    assert len(health["tasks"]) == 1
    assert health["tasks"][0]["name"] == "alice"
    assert health["tasks"][0]["successes"] == 0
    assert health["tasks"][0]["failures"] == 0

    await manager.start()
    await asyncio.sleep(0.06)

    health = manager.health_check()
    assert health["running"] is True
    assert health["tasks"][0]["successes"] >= 1

    await manager.stop()


@pytest.mark.asyncio
async def test_task_failure_does_not_stop_loop():
    """A failing task logs the error but continues running."""
    call_count = 0

    async def failing_task() -> None:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise ValueError("temporary failure")

    manager = LoopManager()
    manager.add_task("flaky", failing_task, interval=0.01)

    await manager.start()
    await asyncio.sleep(0.06)
    await manager.stop()

    assert call_count >= 2


@pytest.mark.asyncio
async def test_add_task_duplicate_name():
    """Duplicate task name raises ValueError."""
    manager = LoopManager()
    manager.add_task("dup", lambda: asyncio.sleep(0), interval=1.0)
    with pytest.raises(ValueError, match="already registered"):
        manager.add_task("dup", lambda: asyncio.sleep(0), interval=1.0)


@pytest.mark.asyncio
async def test_add_task_negative_interval():
    """Non-positive interval raises ValueError."""
    manager = LoopManager()
    with pytest.raises(ValueError, match="positive"):
        manager.add_task("bad", lambda: asyncio.sleep(0), interval=-1)


@pytest.mark.asyncio
async def test_add_task_zero_interval():
    """Zero interval raises ValueError."""
    manager = LoopManager()
    with pytest.raises(ValueError, match="positive"):
        manager.add_task("bad", lambda: asyncio.sleep(0), interval=0)


@pytest.mark.asyncio
async def test_add_task_empty_name():
    """Empty task name raises ValueError."""
    manager = LoopManager()
    with pytest.raises(ValueError, match="non-empty"):
        manager.add_task("", lambda: asyncio.sleep(0), interval=1.0)


@pytest.mark.asyncio
async def test_add_task_after_start_raises():
    """Adding tasks after start raises RuntimeError."""
    manager = LoopManager()
    manager.add_task("existing", lambda: asyncio.sleep(0), interval=1.0)
    await manager.start()
    with pytest.raises(RuntimeError, match="Cannot add tasks after manager has started"):
        manager.add_task("late", lambda: asyncio.sleep(0), interval=1.0)
    await manager.stop()


@pytest.mark.asyncio
async def test_stop_when_not_running():
    """Calling stop() when not running is a no-op."""
    manager = LoopManager()
    await manager.stop()


@pytest.mark.asyncio
async def test_start_stop_multiple():
    """Starting and stopping multiple times is safe."""

    async def my_task() -> None:
        await asyncio.sleep(0.01)

    manager = LoopManager()
    manager.add_task("t", my_task, interval=0.01)

    await manager.start()
    await asyncio.sleep(0.04)
    await manager.stop()

    await manager.start()
    await asyncio.sleep(0.04)
    await manager.stop()

    assert not manager.is_running()


@pytest.mark.asyncio
async def test_task_count():
    """task_count property returns correct count."""
    manager = LoopManager()
    assert manager.task_count == 0
    manager.add_task("a", lambda: asyncio.sleep(0), interval=1.0)
    manager.add_task("b", lambda: asyncio.sleep(0), interval=1.0)
    assert manager.task_count == 2


@pytest.mark.asyncio
async def test_empty_manager():
    """Starting a manager with no tasks doesn't crash."""
    manager = LoopManager()
    await manager.start()
    assert manager.is_running()
    await manager.stop()
    assert not manager.is_running()
