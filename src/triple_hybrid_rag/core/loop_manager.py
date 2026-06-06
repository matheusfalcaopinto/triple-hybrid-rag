"""Continuous Loop Manager for Triple-Hybrid-RAG.

Provides a 24/7 async loop manager that schedules and runs recurring
background tasks with graceful shutdown and health monitoring.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class TaskRunStatus:
    """Runtime status for a single registered loop task."""

    name: str
    interval: float
    last_run: float | None = field(default=None)
    last_duration: float | None = field(default=None)
    successes: int = 0
    failures: int = 0
    running: bool = False


class LoopManager:
    """Continuous loop manager for recurring async background tasks.

    Supports registering tasks with individual intervals, graceful
    shutdown (in-flight tasks complete before exit), and health checks.

    Usage::

        manager = LoopManager()
        manager.add_task("poll_gdelt", my_gdelt_poller, interval=900.0)
        await manager.start()
        # ...
        await manager.stop()
    """

    def __init__(self) -> None:
        self._tasks: dict[str, tuple[Callable[[], Awaitable[None]], float]] = {}
        self._status: dict[str, TaskRunStatus] = {}
        self._running_tasks: set[asyncio.Task[None]] = set()
        self._shutdown_event: asyncio.Event = asyncio.Event()
        self._started: bool = False

    def add_task(
        self,
        name: str,
        fn: Callable[[], Awaitable[None]],
        interval: float,
    ) -> None:
        """Register a recurring async task.

        Args:
            name: Unique task identifier.
            fn: Async callable with no arguments.
            interval: Seconds between task invocations.

        Raises:
            ValueError: If name already registered or interval <= 0.
            RuntimeError: If manager is already running.
        """
        if self._started:
            raise RuntimeError("Cannot add tasks after manager has started")
        if not name:
            raise ValueError("Task name must be non-empty")
        if interval <= 0:
            raise ValueError(f"Interval must be positive, got {interval}")
        if name in self._tasks:
            raise ValueError(f"Task '{name}' is already registered")
        self._tasks[name] = (fn, interval)
        self._status[name] = TaskRunStatus(name=name, interval=interval)

    async def start(self) -> None:
        """Start all registered tasks and begin the loop."""
        if self._started:
            logger.warning("LoopManager already running")
            return
        if not self._tasks:
            logger.warning("LoopManager started with no registered tasks")
        self._started = True
        self._shutdown_event.clear()
        for name, (fn, interval) in self._tasks.items():
            task = asyncio.create_task(
                self._run_task(name, fn, interval),
                name=f"loop-{name}",
            )
            self._running_tasks.add(task)
            task.add_done_callback(self._running_tasks.discard)
        logger.info("LoopManager started with %d task(s)", len(self._tasks))

    async def stop(self) -> None:
        """Signal shutdown and wait for in-flight tasks to complete.

        Sets the shutdown event so tasks finish their current iteration,
        then awaits all running tasks.
        """
        if not self._started:
            return
        logger.info("LoopManager stopping...")
        self._shutdown_event.set()
        if self._running_tasks:
            _ = await asyncio.gather(*self._running_tasks, return_exceptions=True)
        self._started = False
        logger.info("LoopManager stopped")

    def is_running(self) -> bool:
        """Return True if the loop manager is currently running."""
        return self._started

    def health_check(self) -> dict[str, object]:
        """Return health status for all registered tasks.

        Returns:
            dict with ``running``, ``tasks`` (list of per-task status
            dicts).
        """
        return {
            "running": self._started,
            "tasks": [
                {
                    "name": s.name,
                    "interval": s.interval,
                    "last_run": s.last_run,
                    "last_duration": s.last_duration,
                    "successes": s.successes,
                    "failures": s.failures,
                    "running": s.running,
                }
                for s in self._status.values()
            ],
        }

    async def _run_task(
        self,
        name: str,
        fn: Callable[[], Awaitable[None]],
        interval: float,
    ) -> None:
        """Inner loop for a single registered task.

        Continues until shutdown is signalled. Sleeps for the configured
        interval between task invocations.
        """
        status = self._status[name]
        while not self._shutdown_event.is_set():
            status.running = True
            start_time = time.monotonic()
            try:
                await fn()
                status.successes += 1
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Task '%s' failed", name)
                status.failures += 1
            finally:
                status.running = False
                status.last_run = time.time()
                status.last_duration = time.monotonic() - start_time

            try:
                _ = await asyncio.wait_for(
                    self._shutdown_event.wait(),
                    timeout=interval,
                )
                break
            except asyncio.TimeoutError:
                continue

    @property
    def task_count(self) -> int:
        """Return the number of registered tasks."""
        return len(self._tasks)
