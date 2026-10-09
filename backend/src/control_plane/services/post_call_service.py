"""Durable post-call job processing."""

from datetime import UTC, datetime, timedelta

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.config import settings
from control_plane.db.models.call import Call, PostCallJob
from control_plane.observability.metrics import metrics
from control_plane.services.call_service import TERMINAL_STATUSES, call_service
from control_plane.services.sentiment_service import SentimentComputationError, sentiment_service
from control_plane.services.summary_service import (
    SummaryGenerationError,
    SummaryNotReadyError,
    summary_service,
)


class PostCallService:
    """Lease and process durable post-call jobs."""

    async def ensure_job_for_terminal_call(
        self,
        session: AsyncSession,
        call: Call,
    ) -> PostCallJob:
        """Ensure a terminal call has an explicit durable post-call state."""
        if call.status not in TERMINAL_STATUSES:
            raise ValueError("post_call_job_requires_terminal_call")
        return await call_service.ensure_post_call_job(session, call)

    async def lease_due_jobs(
        self,
        session: AsyncSession,
        *,
        limit: int | None = None,
    ) -> list[PostCallJob]:
        """Lease due jobs. Safe for SQLite tests and small worker deployments."""
        now = datetime.now(UTC)
        batch_size = limit or settings.post_call_batch_size
        statement = (
            select(PostCallJob)
            .where(
                or_(
                    PostCallJob.status == "pending",
                    PostCallJob.status == "processing",
                ),
                or_(
                    PostCallJob.status == "processing",
                    PostCallJob.next_attempt_at.is_(None),
                    PostCallJob.next_attempt_at <= now,
                ),
                or_(
                    PostCallJob.status == "pending",
                    PostCallJob.locked_until.is_(None),
                    PostCallJob.locked_until <= now,
                ),
            )
            .order_by(PostCallJob.next_attempt_at, PostCallJob.created_at)
            .limit(batch_size)
        )
        bind = session.get_bind()
        if bind.dialect.name == "postgresql":
            statement = statement.with_for_update(skip_locked=True)

        result = await session.execute(statement)
        jobs = list(result.scalars().all())
        locked_until = now + timedelta(seconds=settings.post_call_lease_seconds)
        for job in jobs:
            job.status = "processing"
            job.locked_until = locked_until
        await session.flush()
        return jobs

    async def process_job(self, session: AsyncSession, job: PostCallJob) -> PostCallJob:
        """Process one leased job idempotently."""
        call = await call_service.get_call(session, job.call_id)
        if call is None:
            await self._mark_failed(job, "call_not_found")
            metrics.record_post_call_job(mode=job.mode, outcome="failed")
            return job

        mode = settings.post_call_mode
        job.mode = mode
        if mode == "disabled":
            job.status = "disabled"
            job.locked_until = None
            job.processed_at = datetime.now(UTC)
            job.last_error = None
            call.post_call_status = "disabled"
            self._record_outcome_metric(call, job, "disabled")
            await session.flush()
            return job

        if mode not in {"fake", "openai"}:
            await self._record_retry_or_failure(call, job, "unsupported_post_call_mode")
            await session.flush()
            return job

        job.attempts += 1
        try:
            await summary_service.generate_summary(session, call.id, mode=mode)
            if call.sentiment_label is None:
                if mode == "fake":
                    call.sentiment_label = "neutral"
                    call.sentiment_score = 0.5
                    call.sentiment_computed_at = datetime.now(UTC)
                else:
                    await sentiment_service.compute_sentiment(session, call.id)
        except SummaryNotReadyError as exc:
            await self._record_retry_or_failure(call, job, str(exc) or type(exc).__name__)
        except SummaryGenerationError as exc:
            await self._record_retry_or_failure(call, job, str(exc) or type(exc).__name__)
        except SentimentComputationError as exc:
            await self._record_retry_or_failure(call, job, exc.code)
        else:
            job.status = "available"
            job.locked_until = None
            job.next_attempt_at = None
            job.last_error = None
            job.processed_at = datetime.now(UTC)
            call.post_call_status = "available"
            self._record_outcome_metric(call, job, "available")

        await session.flush()
        return job

    async def process_due_jobs(self, session: AsyncSession, *, limit: int | None = None) -> int:
        """Lease and process a batch of due jobs."""
        jobs = await self.lease_due_jobs(session, limit=limit)
        for job in jobs:
            await self.process_job(session, job)
        return len(jobs)

    async def _record_retry_or_failure(
        self,
        call: Call,
        job: PostCallJob,
        reason: str,
    ) -> None:
        safe_reason = self._safe_error(reason)
        job.last_error = safe_reason
        job.locked_until = None
        if job.attempts >= min(job.max_attempts, settings.post_call_max_attempts):
            job.status = "failed"
            job.processed_at = datetime.now(UTC)
            job.next_attempt_at = None
            call.post_call_status = "failed"
            self._record_outcome_metric(call, job, "failed")
            return

        job.status = "pending"
        job.next_attempt_at = datetime.now(UTC) + timedelta(
            seconds=settings.post_call_retry_backoff_seconds * max(job.attempts, 1)
        )
        call.post_call_status = "pending"
        self._record_outcome_metric(call, job, "retry")

    async def _mark_failed(self, job: PostCallJob, reason: str) -> None:
        job.status = "failed"
        job.last_error = self._safe_error(reason)
        job.locked_until = None
        job.next_attempt_at = None
        job.processed_at = datetime.now(UTC)

    def _record_outcome_metric(self, call: Call, job: PostCallJob, outcome: str) -> None:
        metrics.record_post_call_job(
            mode=job.mode,
            outcome=outcome,
            lag_seconds=self._terminal_to_processed_lag(call, job),
        )

    def _terminal_to_processed_lag(self, call: Call, job: PostCallJob) -> float | None:
        terminal_at = call.ended_at
        processed_at = job.processed_at or datetime.now(UTC)
        if terminal_at is None:
            return None
        if terminal_at.tzinfo is None:
            terminal_at = terminal_at.replace(tzinfo=UTC)
        if processed_at.tzinfo is None:
            processed_at = processed_at.replace(tzinfo=UTC)
        lag = (processed_at - terminal_at).total_seconds()
        return lag if lag >= 0 else None

    def _safe_error(self, reason: str) -> str:
        """Keep persisted errors useful without storing provider payloads or transcript text."""
        known_reasons = {
            "call_not_found",
            "transcript_unavailable",
            "unsupported_post_call_mode",
            "unsupported_summary_mode",
            "ValueError",
            "OpenAIError",
            "APIError",
            "APITimeoutError",
            "RateLimitError",
        }
        if reason not in known_reasons:
            return "post_call_error"
        allowed = "".join(ch for ch in reason if ch.isalnum() or ch in {"_", "-", "."})
        return (allowed or "post_call_error")[:120]


post_call_service = PostCallService()
