"""P1.2 durable post-call job tests."""

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.config import settings
from control_plane.db.models.call import CallSummary, PostCallJob
from control_plane.observability.metrics import metrics
from control_plane.services.call_service import call_service
from control_plane.services.post_call_service import post_call_service
from control_plane.services.sentiment_service import SentimentComputationError, sentiment_service
from control_plane.services.summary_service import summary_service


class _FakeSentimentMessage:
    def __init__(self, content: str | None) -> None:
        self.content = content


class _FakeSentimentChoice:
    def __init__(self, content: str | None) -> None:
        self.message = _FakeSentimentMessage(content)


class _FakeSentimentResponse:
    def __init__(self, content: str | None) -> None:
        self.choices = [_FakeSentimentChoice(content)]


class _FakeSentimentCompletions:
    def __init__(self, content: str | None) -> None:
        self._content = content

    async def create(self, **_kwargs):
        return _FakeSentimentResponse(self._content)


class _FakeSentimentChat:
    def __init__(self, content: str | None) -> None:
        self.completions = _FakeSentimentCompletions(content)


class _FakeSentimentClient:
    def __init__(self, content: str | None) -> None:
        self.chat = _FakeSentimentChat(content)


@pytest.fixture(autouse=True)
def reset_post_call_metrics() -> None:
    metrics.reset()


async def _terminal_call(db_session: AsyncSession, call_id_suffix: str = "ok"):
    call = await call_service.create_call(
        db_session,
        establishment_id=f"est_post_call_{call_id_suffix}",
        provider="twilio",
        provider_call_sid=f"CApostcall{call_id_suffix}",
        direction="inbound",
        from_e164="+15550002001",
        to_e164="+15550002002",
    )
    call.status = "completed"
    call.ended_at = datetime.now(UTC)
    return call


@pytest.mark.asyncio
async def test_fake_post_call_job_generates_summary_and_sentiment(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "post_call_mode", "fake")

    call = await _terminal_call(db_session)
    await call_service.add_transcript_segment(
        db_session,
        call_id=call.id,
        segment_id="seg-post-call-1",
        speaker="customer",
        text="I need help rescheduling my appointment.",
        started_at=datetime.now(UTC),
        ended_at=datetime.now(UTC),
        idempotency_key="seg-post-call-1",
    )
    call.transcript_status = "available"

    job = await post_call_service.ensure_job_for_terminal_call(db_session, call)
    processed = await post_call_service.process_due_jobs(db_session)

    summary = await call_service.get_summary(db_session, call.id)
    assert processed == 1
    assert job.status == "available"
    assert call.post_call_status == "available"
    assert call.sentiment_label == "neutral"
    assert summary is not None
    assert summary.model_used == "fake-post-call-v1"
    body = metrics.render_prometheus()
    assert 'control_plane_post_call_jobs_total{mode="fake",outcome="available"} 1' in body
    assert 'control_plane_post_call_lag_seconds_bucket{outcome="available",le="+Inf"} 1' in body


@pytest.mark.asyncio
async def test_disabled_post_call_mode_marks_job_and_call_disabled(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "post_call_mode", "disabled")

    call = await _terminal_call(db_session, "disabled")
    job = await post_call_service.ensure_job_for_terminal_call(db_session, call)

    assert job.status == "disabled"
    assert call.post_call_status == "disabled"


@pytest.mark.asyncio
async def test_post_call_job_retries_then_fails_without_transcript(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "post_call_mode", "fake")
    monkeypatch.setattr(settings, "post_call_max_attempts", 2)
    monkeypatch.setattr(settings, "post_call_retry_backoff_seconds", 0)

    call = await _terminal_call(db_session, "retryfail")
    job = await post_call_service.ensure_job_for_terminal_call(db_session, call)

    await post_call_service.process_due_jobs(db_session)
    assert job.status == "pending"
    assert job.attempts == 1
    assert call.post_call_status == "pending"

    await post_call_service.process_due_jobs(db_session)
    assert job.status == "failed"
    assert job.attempts == 2
    assert job.last_error == "transcript_unavailable"
    assert call.post_call_status == "failed"
    body = metrics.render_prometheus()
    assert 'control_plane_post_call_jobs_total{mode="fake",outcome="retry"} 1' in body
    assert 'control_plane_post_call_jobs_total{mode="fake",outcome="failed"} 1' in body
    assert "customer" not in body
    assert "+1555" not in body


@pytest.mark.asyncio
async def test_post_call_job_is_one_per_call_and_processing_lock_recovers(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "post_call_mode", "fake")

    call = await _terminal_call(db_session, "restart")
    await call_service.add_transcript_segment(
        db_session,
        call_id=call.id,
        segment_id="seg-post-call-restart",
        speaker="customer",
        text="Please confirm my booking.",
        started_at=datetime.now(UTC),
        ended_at=datetime.now(UTC),
        idempotency_key="seg-post-call-restart",
    )

    job = await post_call_service.ensure_job_for_terminal_call(db_session, call)
    same_job = await post_call_service.ensure_job_for_terminal_call(db_session, call)
    assert same_job.id == job.id

    job.status = "processing"
    job.locked_until = datetime.now(UTC) - timedelta(seconds=1)
    await db_session.flush()

    processed = await post_call_service.process_due_jobs(db_session)
    summaries = (
        await db_session.execute(select(CallSummary).where(CallSummary.call_id == call.id))
    ).scalars().all()
    jobs = (
        await db_session.execute(select(PostCallJob).where(PostCallJob.call_id == call.id))
    ).scalars().all()

    assert processed == 1
    assert job.status == "available"
    assert len(summaries) == 1
    assert len(jobs) == 1


@pytest.mark.asyncio
async def test_post_call_lease_does_not_release_active_processing_job(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "post_call_mode", "fake")

    call = await _terminal_call(db_session, "activelease")
    job = await post_call_service.ensure_job_for_terminal_call(db_session, call)
    job.status = "processing"
    job.locked_until = datetime.now(UTC) + timedelta(minutes=5)
    await db_session.flush()

    jobs = await post_call_service.lease_due_jobs(db_session)

    assert jobs == []
    assert job.status == "processing"


@pytest.mark.asyncio
async def test_post_call_lease_uses_skip_locked_for_postgresql() -> None:
    class _Dialect:
        name = "postgresql"

    class _Bind:
        dialect = _Dialect()

    class _Scalars:
        def all(self) -> list[PostCallJob]:
            return []

    class _Result:
        def scalars(self) -> _Scalars:
            return _Scalars()

    class _Session:
        captured_statement = None

        def get_bind(self) -> _Bind:
            return _Bind()

        async def execute(self, statement):  # type: ignore[no-untyped-def]
            self.captured_statement = statement
            return _Result()

        async def flush(self) -> None:
            return None

    session = _Session()

    jobs = await post_call_service.lease_due_jobs(session)  # type: ignore[arg-type]

    assert jobs == []
    assert session.captured_statement is not None
    assert session.captured_statement._for_update_arg is not None
    assert session.captured_statement._for_update_arg.skip_locked is True


def test_post_call_job_error_sanitizer_does_not_persist_sensitive_payload() -> None:
    sensitive = "customer said my token is sk_live_123 and phone is +15550001111"

    assert post_call_service._safe_error(sensitive) == "post_call_error"
    assert post_call_service._safe_error("transcript_unavailable") == "transcript_unavailable"


@pytest.mark.asyncio
async def test_openai_post_call_retries_then_fails_when_sentiment_provider_fails(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Configured sentiment provider failures must not mark post-call artifacts available."""
    monkeypatch.setattr(settings, "post_call_mode", "openai")
    monkeypatch.setattr(settings, "post_call_max_attempts", 2)
    monkeypatch.setattr(settings, "post_call_retry_backoff_seconds", 0)

    async def generate_summary(
        session: AsyncSession,
        call_id: str,
        *,
        mode: str = "openai",
    ) -> CallSummary | None:
        return CallSummary(
            id=f"sum_{call_id}",
            call_id=call_id,
            summary_text="Summary succeeded.",
            key_points=[],
            action_items=[],
            model_used=f"{mode}-test",
        )

    async def fail_sentiment(session: AsyncSession, call_id: str) -> dict[str, str | float] | None:
        raise SentimentComputationError("OpenAIError")

    monkeypatch.setattr(summary_service, "generate_summary", generate_summary)
    monkeypatch.setattr(sentiment_service, "compute_sentiment", fail_sentiment)

    call = await _terminal_call(db_session, "sentimentfail")
    await call_service.add_transcript_segment(
        db_session,
        call_id=call.id,
        segment_id="seg-post-call-sentiment-fail",
        speaker="customer",
        text="I am unhappy with the provider response.",
        started_at=datetime.now(UTC),
        ended_at=datetime.now(UTC),
        idempotency_key="seg-post-call-sentiment-fail",
    )
    call.transcript_status = "available"
    job = await post_call_service.ensure_job_for_terminal_call(db_session, call)

    await post_call_service.process_due_jobs(db_session)
    assert job.status == "pending"
    assert job.attempts == 1
    assert job.last_error == "OpenAIError"
    assert call.post_call_status == "pending"
    assert call.sentiment_label is None

    await post_call_service.process_due_jobs(db_session)
    assert job.status == "failed"
    assert job.attempts == 2
    assert job.last_error == "OpenAIError"
    assert call.post_call_status == "failed"
    assert call.sentiment_label is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider_content",
    [
        None,
        "",
        "{}",
        "[]",
        '{"label": "happy", "score": 0.5}',
        '{"label": "neutral", "score": "0.5"}',
        '{"label": "neutral", "score": NaN}',
        '{"label": "neutral", "score": 1.5}',
    ],
)
async def test_sentiment_provider_malformed_response_raises_retry_error(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    provider_content: str | None,
) -> None:
    """Malformed provider results must be retried instead of stored as neutral sentiment."""
    monkeypatch.setattr(sentiment_service, "_client", _FakeSentimentClient(provider_content))

    call = await _terminal_call(db_session, f"malformed{hash(provider_content)}")
    await call_service.add_transcript_segment(
        db_session,
        call_id=call.id,
        segment_id=f"seg-post-call-malformed-{hash(provider_content)}",
        speaker="customer",
        text="This response should require validated provider sentiment.",
        started_at=datetime.now(UTC),
        ended_at=datetime.now(UTC),
        idempotency_key=f"seg-post-call-malformed-{hash(provider_content)}",
    )

    with pytest.raises(SentimentComputationError) as exc_info:
        await sentiment_service.compute_sentiment(db_session, call.id)

    assert exc_info.value.code == "ValueError"
    assert call.sentiment_label is None
    assert call.sentiment_score is None


@pytest.mark.asyncio
async def test_openai_post_call_retries_when_sentiment_provider_returns_malformed_response(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed configured-provider results must not mark post-call artifacts available."""
    monkeypatch.setattr(settings, "post_call_mode", "openai")
    monkeypatch.setattr(settings, "post_call_max_attempts", 1)
    monkeypatch.setattr(sentiment_service, "_client", _FakeSentimentClient("{}"))

    async def generate_summary(
        session: AsyncSession,
        call_id: str,
        *,
        mode: str = "openai",
    ) -> CallSummary | None:
        return CallSummary(
            id=f"sum_{call_id}",
            call_id=call_id,
            summary_text="Summary succeeded.",
            key_points=[],
            action_items=[],
            model_used=f"{mode}-test",
        )

    monkeypatch.setattr(summary_service, "generate_summary", generate_summary)

    call = await _terminal_call(db_session, "sentimentmalformed")
    await call_service.add_transcript_segment(
        db_session,
        call_id=call.id,
        segment_id="seg-post-call-sentiment-malformed",
        speaker="customer",
        text="The provider returned malformed sentiment JSON.",
        started_at=datetime.now(UTC),
        ended_at=datetime.now(UTC),
        idempotency_key="seg-post-call-sentiment-malformed",
    )
    call.transcript_status = "available"
    job = await post_call_service.ensure_job_for_terminal_call(db_session, call)

    await post_call_service.process_due_jobs(db_session)

    assert job.status == "failed"
    assert job.attempts == 1
    assert job.last_error == "ValueError"
    assert call.post_call_status == "failed"
    assert call.sentiment_label is None
    assert call.sentiment_score is None
