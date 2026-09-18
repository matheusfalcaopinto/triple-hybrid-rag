from __future__ import annotations

import asyncio
import json
from contextlib import AbstractAsyncContextManager
from io import StringIO
from typing import Any

import pytest

from triple_hybrid_rag import cli, cli_feedback
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.feedback import (
    DashboardFeedbackRepository,
    FeedbackSubmission,
    FeedbackValidationError,
)


class _FeedbackConnection:
    def __init__(self, traces: set[tuple[str, str]] | None = None) -> None:
        self.traces = traces or set()
        self.execute_calls: list[tuple[Any, ...]] = []
        self.fetchrow_calls: list[tuple[Any, ...]] = []

    async def fetchrow(self, *args: Any) -> dict[str, Any] | None:
        self.fetchrow_calls.append(args)
        tenant_id = str(args[1])
        trace_id = str(args[2])
        if (tenant_id, trace_id) in self.traces:
            return {"tenant_id": tenant_id, "trace_id": trace_id}
        return None

    async def execute(self, *args: Any) -> str:
        self.execute_calls.append(args)
        return "INSERT 0 1"


class _Acquire(AbstractAsyncContextManager[_FeedbackConnection]):
    def __init__(self, connection: _FeedbackConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> _FeedbackConnection:
        return self.connection

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class _FeedbackPool:
    def __init__(self, traces: set[tuple[str, str]] | None = None) -> None:
        self.connection = _FeedbackConnection(traces)
        self.close_calls = 0

    def acquire(self) -> _Acquire:
        return _Acquire(self.connection)

    async def close(self) -> None:
        self.close_calls += 1


class _UndefinedFeedbackTableError(RuntimeError):
    sqlstate = "42P01"


class _MissingFeedbackTableConnection(_FeedbackConnection):
    async def execute(self, *args: Any) -> str:
        self.execute_calls.append(args)
        if "insert into rag_dashboard_feedback" in str(args[0]).lower():
            raise _UndefinedFeedbackTableError("relation rag_dashboard_feedback does not exist")
        return "SELECT 1"


class _MissingFeedbackTablePool(_FeedbackPool):
    def __init__(self, traces: set[tuple[str, str]] | None = None) -> None:
        self.connection = _MissingFeedbackTableConnection(traces)
        self.close_calls = 0


async def _submit(
    pool: _FeedbackPool | None,
    submission: FeedbackSubmission,
    *,
    tenant_id: str = "tenant-a",
    subject: str = "alice@example.test",
):
    return await DashboardFeedbackRepository(pool).submit(
        submission,
        tenant_id=tenant_id,
        subject=subject,
        feedback_id="feedback-1",
    )


def test_feedback_repository_persists_to_canonical_table_with_redacted_metadata() -> None:
    pool = _FeedbackPool({("tenant-a", "trace-a")})

    record = asyncio.run(
        _submit(
            pool,
            FeedbackSubmission(
                trace_id="trace-a",
                target_kind="answer",
                rating=1,
                outcome="helpful",
                tags=("accurate",),
                comment="raw user comment with sk-test-secret",
                metadata={"api_key": "sk-test-secret", "source": "studio"},
            ),
        )
    )

    assert record.persistence.status == "persisted"
    assert record.comment and record.comment.startswith("sha256:")
    assert record.comment != "raw user comment with sk-test-secret"
    assert "sk-test-secret" not in json.dumps(record.to_public_dict())
    assert len(pool.connection.fetchrow_calls) == 1
    assert len(pool.connection.execute_calls) == 1
    insert = pool.connection.execute_calls[0]
    assert "insert into rag_dashboard_feedback" in str(insert[0]).lower()
    assert insert[1:7] == (
        "feedback-1",
        "tenant-a",
        "trace-a",
        "alice@example.test",
        "answer",
        "trace-a",
    )
    metadata = json.loads(insert[10])
    assert metadata["api_key"]["redacted"] is True
    assert metadata["comment"] == record.comment
    assert "raw user comment" not in insert[10]


def test_feedback_repository_rejects_trace_from_another_tenant_before_insert() -> None:
    pool = _FeedbackPool({("tenant-a", "trace-a")})

    with pytest.raises(FeedbackValidationError, match="trace_id does not belong to tenant"):
        asyncio.run(
            _submit(
                pool,
                FeedbackSubmission(trace_id="trace-a", rating=1),
                tenant_id="tenant-b",
            )
        )

    assert len(pool.connection.fetchrow_calls) == 1
    assert pool.connection.execute_calls == []


@pytest.mark.parametrize("rating", [float("nan"), float("inf"), float("-inf"), True, False])
def test_feedback_repository_rejects_non_finite_or_boolean_ratings(rating: Any) -> None:
    with pytest.raises(FeedbackValidationError, match="finite number"):
        asyncio.run(
            _submit(
                None,
                FeedbackSubmission(target_kind="answer", target_id="answer-1", rating=rating),
            )
        )


def test_feedback_repository_supports_validated_deferred_mode_without_pool() -> None:
    record = asyncio.run(
        _submit(
            None,
            FeedbackSubmission(target_kind="history", target_id="answer-1", rating=-1),
        )
    )

    assert record.persistence.to_dict() == {
        "status": "skipped",
        "target": "rag_dashboard_feedback",
        "reason": "db_unavailable",
    }
    assert record.target_id == "answer-1"


def test_feedback_cli_submits_tenant_scoped_record_to_content_database_and_redacts_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = _FeedbackPool({("tenant-a", "trace-cli")})
    create_pool_calls: list[tuple[Any, ...]] = []

    async def fake_create_pool(*args: Any, **kwargs: Any) -> _FeedbackPool:
        create_pool_calls.append((*args, kwargs))
        return pool

    monkeypatch.setenv(
        "THR_AGENT_DATABASE_URL",
        "postgresql://workflow-user:workflow-pass@db.example/workflow",
    )
    monkeypatch.setattr(
        cli_feedback,
        "get_settings",
        lambda: RAGConfig.model_validate(
            {"database_url": "postgresql://content-user:content-pass@db.example/content"}
        ),
    )
    monkeypatch.setattr(cli_feedback.asyncpg, "create_pool", fake_create_pool)

    output = StringIO()
    code = cli_feedback.run_feedback_command(
        [
            "submit",
            "--tenant",
            "tenant-a",
            "--subject",
            "alice@example.test",
            "--trace-id",
            "trace-cli",
            "--rating",
            "1",
            "--outcome",
            "helpful",
            "--comment",
            "raw cli comment",
            "--metadata-json",
            '{"api_key":"sk-cli-secret","source":"cli"}',
        ],
        output_stream=output,
    )

    payload = json.loads(output.getvalue())
    assert code == 0
    assert payload["status"] == "ok"
    assert payload["feedback"]["tenant_id"] == "tenant-a"
    assert payload["feedback"]["comment"].startswith("sha256:")
    assert "sk-cli-secret" not in output.getvalue()
    assert create_pool_calls == [
        (
            "postgresql://content-user:content-pass@db.example/content",
            {"min_size": 1, "max_size": 2},
        )
    ]
    insert_calls = [
        call
        for call in pool.connection.execute_calls
        if "insert into rag_dashboard_feedback" in str(call[0]).lower()
    ]
    assert len(insert_calls) == 1
    assert pool.close_calls == 1
    metadata = json.loads(insert_calls[0][10])
    assert metadata["api_key"]["redacted"] is True


def test_thr_feedback_dispatch_uses_registered_public_cli(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pool = _FeedbackPool({("tenant-a", "trace-public")})

    async def fake_create_pool(*_args: Any, **_kwargs: Any) -> _FeedbackPool:
        return pool

    monkeypatch.setattr(
        cli_feedback,
        "get_settings",
        lambda: RAGConfig.model_validate({"database_url": "postgresql://content/db"}),
    )
    monkeypatch.setattr(cli_feedback.asyncpg, "create_pool", fake_create_pool)
    monkeypatch.setattr(
        "sys.argv",
        [
            "thr",
            "feedback",
            "submit",
            "--tenant",
            "tenant-a",
            "--subject",
            "alice@example.test",
            "--trace-id",
            "trace-public",
            "--rating",
            "1",
        ],
    )

    with pytest.raises(SystemExit) as excinfo:
        cli.main()

    payload = json.loads(capsys.readouterr().out)
    assert excinfo.value.code == 0
    assert payload["status"] == "ok"
    assert payload["feedback"]["tenant_id"] == "tenant-a"
    assert any(
        "insert into rag_dashboard_feedback" in str(call[0]).lower()
        for call in pool.connection.execute_calls
    )


def test_feedback_cli_rejects_nan_rating_without_db_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    async def fake_create_pool(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal called
        called = True
        return object()

    monkeypatch.setattr(cli_feedback.asyncpg, "create_pool", fake_create_pool)

    output = StringIO()
    code = cli_feedback.run_feedback_command(
        [
            "submit",
            "--tenant",
            "tenant-a",
            "--subject",
            "alice@example.test",
            "--target-id",
            "answer-1",
            "--rating",
            "nan",
        ],
        output_stream=output,
    )

    payload = json.loads(output.getvalue())
    assert code == 2
    assert payload["status"] == "invalid"
    assert "finite number" in payload["error"]
    assert called is False


def test_feedback_cli_fails_when_feedback_table_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = _MissingFeedbackTablePool({("tenant-a", "trace-cli")})

    async def fake_create_pool(*_args: Any, **_kwargs: Any) -> _MissingFeedbackTablePool:
        return pool

    monkeypatch.setattr(
        cli_feedback,
        "get_settings",
        lambda: RAGConfig.model_validate({"database_url": "postgresql://content/db"}),
    )
    monkeypatch.setattr(cli_feedback.asyncpg, "create_pool", fake_create_pool)

    output = StringIO()
    code = cli_feedback.run_feedback_command(
        [
            "submit",
            "--tenant",
            "tenant-a",
            "--subject",
            "alice@example.test",
            "--trace-id",
            "trace-cli",
            "--rating",
            "1",
        ],
        output_stream=output,
    )

    payload = json.loads(output.getvalue())
    assert code == 1
    assert payload["status"] == "error"
    assert payload["reason"] == "feedback_persistence_unavailable"
    assert payload["feedback"]["persistence"] == {
        "status": "deferred",
        "target": "rag_dashboard_feedback",
        "reason": "feedback_table_not_in_schema",
    }
    assert pool.close_calls == 1


def test_feedback_cli_rejects_invalid_rating_without_db_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    async def fake_create_pool(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal called
        called = True
        return object()

    monkeypatch.setattr(cli_feedback.asyncpg, "create_pool", fake_create_pool)

    output = StringIO()
    code = cli_feedback.run_feedback_command(
        [
            "submit",
            "--tenant",
            "tenant-a",
            "--subject",
            "alice@example.test",
            "--target-id",
            "answer-1",
            "--rating",
            "5",
        ],
        output_stream=output,
    )

    payload = json.loads(output.getvalue())
    assert code == 2
    assert payload["status"] == "invalid"
    assert "rating" in payload["error"]
    assert called is False
