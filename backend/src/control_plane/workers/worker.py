"""Background worker for periodic tasks."""

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select

from control_plane.config import settings
from control_plane.db.models.call import Call
from control_plane.db.models.runtime import Runtime
from control_plane.db.session import close_db, init_db, session_context
from control_plane.events.broker import event_broker
from control_plane.services.campaign_service import campaign_service
from control_plane.services.handoff_fallback_service import handoff_fallback_service
from control_plane.services.post_call_service import post_call_service
from control_plane.services.runtime_manager import runtime_manager, runtime_policy_issues

logger = logging.getLogger(__name__)


class Worker:
    """Background worker for scheduled tasks."""

    def __init__(self) -> None:
        self.running = False
        self._tasks: list[asyncio.Task[Any]] = []

    async def start(self) -> None:
        """Start background tasks."""
        self.running = True
        logger.info("Starting background worker")

        # Start all task loops
        self._tasks = [
            asyncio.create_task(self._runtime_health_loop()),
            asyncio.create_task(self._summary_loop()),
            asyncio.create_task(self._campaign_loop()),
            asyncio.create_task(self._handoff_fallback_loop()),
        ]

    async def stop(self) -> None:
        """Stop background tasks."""
        self.running = False
        logger.info("Stopping background worker")

        for task in self._tasks:
            task.cancel()

        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []

    async def _runtime_health_loop(self) -> None:
        """Check runtime health periodically."""
        interval = 30  # seconds

        while self.running:
            try:
                async with session_context() as session:
                    # Get all runtimes
                    result = await session.execute(select(Runtime))
                    runtimes = result.scalars().all()

                    for runtime in runtimes:
                        if runtime.status not in ["running", "starting", "draining"]:
                            continue

                        issues = runtime_policy_issues(runtime)
                        if issues:
                            runtime.status = "error"
                            runtime.is_ready = False
                            runtime.ready_issues = issues
                            continue

                        try:
                            # Check container status
                            container_status = await runtime_manager.get_container_status(
                                runtime.container_name
                            )

                            # Check health endpoint
                            health = await runtime_manager.check_runtime_health(
                                runtime.base_url
                            )

                            # Update runtime record
                            runtime.last_health_check_at = datetime.now(UTC)
                            runtime.is_ready = health.get("ready", False)
                            runtime.ready_issues = health.get("issues")

                            if container_status.get("status") == "running":
                                if runtime.status == "starting" and runtime.is_ready:
                                    runtime.status = "running"
                            elif container_status.get("status") == "exited":
                                runtime.status = "stopped"
                                runtime.is_ready = False

                        except Exception as e:
                            logger.error(f"Health check failed for {runtime.id}: {e}")
                            runtime.is_ready = False
                            runtime.ready_issues = [str(e)]

                    await session.commit()

            except Exception as e:
                logger.error(f"Runtime health loop error: {e}")

            await asyncio.sleep(interval)

    async def _handoff_fallback_loop(self) -> None:
        """Process expired/declined handoff fallback actions."""
        interval = settings.handoff_fallback_worker_interval_seconds
        worker_id = "control-plane-handoff-fallback-worker"

        while self.running:
            try:
                async with session_context() as session:
                    processed = await handoff_fallback_service.process_due_fallbacks(
                        session,
                        worker_id=worker_id,
                        limit=10,
                    )
                    if processed:
                        logger.info("Processed %s handoff fallbacks", processed)
                    await session.commit()

            except Exception as e:
                logger.error("Handoff fallback loop error: %s", type(e).__name__)

            await asyncio.sleep(interval)

    async def _summary_loop(self) -> None:
        """Generate post-call artifacts for terminal calls."""
        interval = 30  # seconds

        while self.running:
            try:
                async with session_context() as session:
                    result = await session.execute(
                        select(Call)
                        .where(
                            Call.status.in_(["completed", "failed", "busy", "no_answer", "cancelled"]),
                            Call.ended_at.isnot(None),
                        )
                        .limit(10)
                    )
                    calls = result.scalars().all()

                    for call in calls:
                        await post_call_service.ensure_job_for_terminal_call(session, call)

                    processed = await post_call_service.process_due_jobs(session, limit=10)
                    if processed:
                        logger.info("Processed %s post-call jobs", processed)
                    await session.commit()

            except Exception as e:
                logger.error("Post-call loop error: %s", type(e).__name__)

            await asyncio.sleep(interval)

    async def _campaign_loop(self) -> None:
        """Process campaign dialing."""
        interval = 10  # seconds

        while self.running:
            try:
                async with session_context() as session:
                    result = await campaign_service.process_due_campaigns(session)
                    if result.dispatched or result.skipped or result.retried or result.failed:
                        logger.info(
                            "Campaign worker tick dispatched=%s skipped=%s retried=%s failed=%s",
                            result.dispatched,
                            result.skipped,
                            result.retried,
                            result.failed,
                        )
                    await session.commit()

            except Exception as e:
                logger.error(f"Campaign loop error: {e}")

            await asyncio.sleep(interval)


# Singleton instance
worker = Worker()


async def run_worker() -> None:
    """Run the worker."""
    await init_db()
    try:
        await event_broker.start()
        await worker.start()

        while worker.running:
            await asyncio.sleep(1)
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await worker.stop()
        await event_broker.stop()
        await close_db()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_worker())
