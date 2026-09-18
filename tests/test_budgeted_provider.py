from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Mapping, Sequence
from typing import Any, cast
from uuid import uuid4

import pytest

from triple_hybrid_rag.agents.budgeted_provider import (
    BudgetedLLMProvider,
    BudgetedProviderError,
    LLMGenerationResult,
    LLMGenerationUsage,
    TokenPricing,
    budget_reservation_id,
    estimate_token_upper_bound,
)
from triple_hybrid_rag.agents.session_budget import SessionBudgetService
from triple_hybrid_rag.config import RAGConfig


class _Tx:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _Acquire:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn

    async def __aenter__(self) -> _FakeConn:
        return self._conn

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _FakeConn:
    def __init__(self) -> None:
        self.rows: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.update_count = 0

    def transaction(self) -> _Tx:
        return _Tx()

    async def fetchrow(self, query: str, *args: object) -> Mapping[str, Any] | None:
        tenant_id, session_id, subject_id = cast(tuple[str, str, str], args[:3])
        row = self.rows.get((tenant_id, session_id, subject_id))
        if row is None:
            return None
        return {
            "metadata": row.get("metadata", {}),
            "tenant_id": tenant_id,
            "session_id": session_id,
            "subject_id": subject_id,
        }

    async def execute(self, query: str, *args: object) -> str:
        if "set_config" in query:
            return "SELECT 1"
        if "UPDATE rag_session_state" in query:
            tenant_id, session_id, subject_id, metadata_json = cast(
                tuple[str, str, str, str], args[:4]
            )
            self.rows[(tenant_id, session_id, subject_id)]["metadata"] = json.loads(metadata_json)
            self.update_count += 1
            return "UPDATE 1"
        if "INSERT INTO rag_audit_events" in query:
            return "INSERT 0 1"
        raise AssertionError(f"unexpected SQL: {query}")


class _FakePool:
    def __init__(self, conn: _FakeConn) -> None:
        self.conn = conn

    def acquire(self) -> _Acquire:
        return _Acquire(self.conn)


class _UsageProvider:
    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11435",
        provider_name: str = "unit-provider",
    ) -> None:
        self.model = "unit-llm"
        self.base_url = base_url
        self.provider_name = provider_name
        self.calls = 0
        self.closed = False
        self.fail: BaseException | None = None
        self.json_schema_calls: list[Mapping[str, object] | None] = []

    async def generate_with_usage(
        self,
        prompt: str,
        *,
        tenant_id: str,
        context: Sequence[str] = (),
        max_output_tokens: int,
        json_schema: Mapping[str, object] | None = None,
    ) -> LLMGenerationResult:
        self.calls += 1
        self.json_schema_calls.append(json_schema)
        if self.fail is not None:
            raise self.fail
        return LLMGenerationResult(
            text=f"answer:{prompt}:{tenant_id}:{len(context)}:{max_output_tokens}",
            usage=LLMGenerationUsage(
                prompt_tokens=3,
                completion_tokens=2,
                total_tokens=5,
                model=self.model,
                provider=self.provider_name,
            ),
        )

    async def close(self) -> None:
        self.closed = True


def _config(**overrides: Any) -> RAGConfig:
    values: dict[str, Any] = {
        "_env_file": None,
        "rag_config_toml_path": "",
        "rag_budget_enforcer_enabled": True,
        "rag_budget_max_tokens_per_session": 100,
        "rag_budget_max_cost_per_session": None,
    }
    values.update(overrides)
    return cast(RAGConfig, cast(Any, RAGConfig)(**values))


def _budgeted(
    *,
    config: RAGConfig | None = None,
    provider: _UsageProvider | None = None,
    conn: _FakeConn | None = None,
    pricing: Mapping[str, TokenPricing] | None = None,
) -> tuple[BudgetedLLMProvider, _UsageProvider, _FakeConn]:
    fake_conn = conn or _FakeConn()
    fake_conn.rows[("tenant-a", "budget-session", "subject-a")] = {"metadata": {}}
    service = SessionBudgetService(_FakePool(fake_conn), config or _config())
    usage_provider = provider or _UsageProvider()
    wrapper = BudgetedLLMProvider(
        usage_provider,
        service,
        config or _config(),
        tenant_id="tenant-a",
        subject_id="subject-a",
        budget_session_id="budget-session",
        provider_name=usage_provider.provider_name,
        pricing=pricing,
    )
    return wrapper, usage_provider, fake_conn


@pytest.mark.asyncio
async def test_budgeted_provider_reserves_before_call_and_finalizes_observed_usage() -> None:
    wrapper, provider, conn = _budgeted()

    result = await wrapper.generate_with_usage(
        "hello", tenant_id="tenant-a", context=("system",), max_output_tokens=8
    )

    assert result.text.startswith("answer:hello")
    assert provider.calls == 1
    state = conn.rows[("tenant-a", "budget-session", "subject-a")]["metadata"]["agent_budget"]
    assert state["used_tokens"] == 5
    assert state["reserved_tokens"] == 0
    assert len(state["reservations"]) == 1
    reservation = next(iter(state["reservations"].values()))
    assert reservation["status"] == "finalized"
    assert reservation["actual_tokens"] == 5


@pytest.mark.asyncio
async def test_budgeted_provider_includes_json_schema_in_budget_and_reservation() -> None:
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    wrapper, provider, conn = _budgeted(config=_config(rag_budget_max_tokens_per_session=1000))

    await wrapper.generate_with_usage(
        "hello",
        tenant_id="tenant-a",
        max_output_tokens=8,
        invocation_id="schema-call",
        json_schema=schema,
    )

    assert provider.json_schema_calls == [schema]
    state = conn.rows[("tenant-a", "budget-session", "subject-a")]["metadata"]["agent_budget"]
    reservation = next(iter(state["reservations"].values()))
    assert reservation["max_tokens"] == estimate_token_upper_bound(
        "hello", (), 8, json_schema=schema
    )
    legacy_id = budget_reservation_id(
        invocation_id="schema-call",
        session_id="budget-session",
        tenant_id="tenant-a",
        subject_id="subject-a",
        provider="unit-provider",
        model="unit-llm",
        prompt="hello",
        context=(),
        max_output_tokens=8,
        endpoint="http://127.0.0.1:11435",
        pricing_binding="pricing:none",
    )
    assert legacy_id not in state["reservations"]


@pytest.mark.asyncio
async def test_budgeted_provider_rejects_json_schema_when_provider_cannot_accept_it() -> None:
    class LegacyUsageProvider:
        model = "unit-llm"
        base_url = "http://127.0.0.1:11435"
        provider_name = "unit-provider"

        def __init__(self) -> None:
            self.calls = 0

        async def generate_with_usage(
            self,
            prompt: str,
            *,
            tenant_id: str,
            context: Sequence[str] = (),
            max_output_tokens: int,
        ) -> LLMGenerationResult:
            del prompt, tenant_id, context, max_output_tokens
            self.calls += 1
            return LLMGenerationResult(
                text="legacy",
                usage=LLMGenerationUsage(
                    prompt_tokens=3,
                    completion_tokens=2,
                    total_tokens=5,
                    model=self.model,
                    provider=self.provider_name,
                ),
            )

    provider = LegacyUsageProvider()
    wrapper, _provider, conn = _budgeted(provider=cast(Any, provider))

    with pytest.raises(BudgetedProviderError) as exc:
        await wrapper.generate_with_usage(
            "hello",
            tenant_id="tenant-a",
            max_output_tokens=8,
            json_schema={"type": "object"},
        )

    assert exc.value.code == "structured_output_unavailable"
    assert provider.calls == 0
    assert conn.update_count == 0


@pytest.mark.asyncio
async def test_budgeted_provider_does_not_call_provider_when_budget_rejects() -> None:
    wrapper, provider, _conn = _budgeted(config=_config(rag_budget_max_tokens_per_session=1))

    with pytest.raises(BudgetedProviderError) as exc:
        await wrapper.generate_with_usage("hello", tenant_id="tenant-a", max_output_tokens=8)

    assert exc.value.code == "budget_exceeded"
    assert provider.calls == 0


@pytest.mark.asyncio
async def test_budgeted_provider_keeps_pending_reservation_after_timeout() -> None:
    provider = _UsageProvider()
    provider.fail = TimeoutError("provider timeout")
    wrapper, _provider, conn = _budgeted(provider=provider)

    with pytest.raises(TimeoutError):
        await wrapper.generate_with_usage(
            "hello", tenant_id="tenant-a", max_output_tokens=8, invocation_id="retry-1"
        )
    with pytest.raises(BudgetedProviderError) as retry:
        await wrapper.generate_with_usage(
            "hello", tenant_id="tenant-a", max_output_tokens=8, invocation_id="retry-1"
        )

    assert retry.value.code == "reservation_pending"
    assert provider.calls == 1
    state = conn.rows[("tenant-a", "budget-session", "subject-a")]["metadata"]["agent_budget"]
    assert state["reserved_tokens"] > 0
    assert next(iter(state["reservations"].values()))["status"] == "pending"


@pytest.mark.asyncio
async def test_budgeted_provider_replays_finalized_invocation_without_reexecution() -> None:
    wrapper, provider, conn = _budgeted()

    first = await wrapper.generate_with_usage(
        "hello", tenant_id="tenant-a", max_output_tokens=8, invocation_id="call-1"
    )
    replayed = await wrapper.generate_with_usage(
        "hello", tenant_id="tenant-a", max_output_tokens=8, invocation_id="call-1"
    )

    assert replayed == first
    assert provider.calls == 1
    reservation = next(
        iter(
            conn.rows[("tenant-a", "budget-session", "subject-a")]["metadata"]["agent_budget"][
                "reservations"
            ].values()
        )
    )
    assert reservation["status"] == "finalized"
    assert reservation["replay_result"]["text"] == first.text


@pytest.mark.asyncio
async def test_budgeted_provider_allows_same_prompt_as_separate_invocations() -> None:
    wrapper, provider, conn = _budgeted()

    await wrapper.generate_with_usage("hello", tenant_id="tenant-a", max_output_tokens=8)
    await wrapper.generate_with_usage("hello", tenant_id="tenant-a", max_output_tokens=8)

    state = conn.rows[("tenant-a", "budget-session", "subject-a")]["metadata"]["agent_budget"]
    assert provider.calls == 2
    assert state["used_tokens"] == 10
    assert len(state["reservations"]) == 2


@pytest.mark.asyncio
async def test_budgeted_provider_finalizes_pending_replay_without_provider_call() -> None:
    wrapper, provider, conn = _budgeted()
    reservation_id = budget_reservation_id(
        invocation_id="call-recover",
        session_id="budget-session",
        tenant_id="tenant-a",
        subject_id="subject-a",
        provider="unit-provider",
        model="unit-llm",
        prompt="hello",
        context=(),
        max_output_tokens=8,
        endpoint="http://127.0.0.1:11435",
        pricing_binding="pricing:none",
    )
    max_tokens = estimate_token_upper_bound("hello", (), 8)
    conn.rows[("tenant-a", "budget-session", "subject-a")]["metadata"] = {
        "agent_budget": {
            "schema_version": 1,
            "used_tokens": 0,
            "reserved_tokens": max_tokens,
            "used_cost": 0.0,
            "reserved_cost": 0.0,
            "reservations": {
                reservation_id: {
                    "reservation_id": reservation_id,
                    "model": "unit-llm",
                    "max_tokens": max_tokens,
                    "max_cost": None,
                    "status": "pending",
                    "created_at": "2026-09-08T00:00:00+00:00",
                    "finalized_at": None,
                    "actual_tokens": None,
                    "actual_cost": None,
                    "replay_result": {
                        "schema_version": 1,
                        "kind": "llm_generation",
                        "text": "persisted answer",
                        "usage": {
                            "prompt_tokens": 3,
                            "completion_tokens": 2,
                            "total_tokens": 5,
                            "model": "unit-llm",
                            "provider": "unit-provider",
                        },
                    },
                }
            },
        }
    }

    result = await wrapper.generate_with_usage(
        "hello", tenant_id="tenant-a", max_output_tokens=8, invocation_id="call-recover"
    )

    assert result.text == "persisted answer"
    assert provider.calls == 0
    state = conn.rows[("tenant-a", "budget-session", "subject-a")]["metadata"]["agent_budget"]
    assert state["used_tokens"] == 5
    assert state["reserved_tokens"] == 0
    assert state["reservations"][reservation_id]["status"] == "finalized"


@pytest.mark.asyncio
async def test_budgeted_provider_finalize_storage_failure_leaves_unknown_pending() -> None:
    class FailingFinalizeConn(_FakeConn):
        async def execute(self, query: str, *args: object) -> str:
            if "UPDATE rag_session_state" in query and self.update_count == 1:
                raise RuntimeError("db lost after provider")
            return await super().execute(query, *args)

    conn: _FakeConn = FailingFinalizeConn()
    wrapper, provider, conn = _budgeted(conn=conn)

    with pytest.raises(RuntimeError, match="db lost after provider"):
        await wrapper.generate_with_usage(
            "hello", tenant_id="tenant-a", max_output_tokens=8, invocation_id="call-uncertain"
        )
    with pytest.raises(BudgetedProviderError) as retry:
        await wrapper.generate_with_usage(
            "hello", tenant_id="tenant-a", max_output_tokens=8, invocation_id="call-uncertain"
        )

    assert retry.value.code == "reservation_pending"
    assert provider.calls == 1
    reservation = next(
        iter(
            conn.rows[("tenant-a", "budget-session", "subject-a")]["metadata"]["agent_budget"][
                "reservations"
            ].values()
        )
    )
    assert reservation["status"] == "pending"
    assert reservation.get("replay_result") is None


@pytest.mark.asyncio
async def test_budgeted_provider_requires_pricing_for_external_cost_budget_before_effect() -> None:
    provider = _UsageProvider(base_url="https://api.example.invalid/v1")
    wrapper, provider, _conn = _budgeted(
        config=_config(rag_budget_max_cost_per_session=0.01),
        provider=provider,
    )

    with pytest.raises(BudgetedProviderError) as exc:
        await wrapper.generate_with_usage("hello", tenant_id="tenant-a", max_output_tokens=8)

    assert exc.value.code == "missing_pricing"
    assert provider.calls == 0


@pytest.mark.asyncio
async def test_budgeted_provider_uses_explicit_pricing_for_external_cost_budget() -> None:
    provider = _UsageProvider(base_url="https://api.example.invalid/v1")
    wrapper, provider, conn = _budgeted(
        config=_config(rag_budget_max_cost_per_session=0.01),
        provider=provider,
        pricing={"unit-llm": TokenPricing(prompt_per_1k=0.001, completion_per_1k=0.002)},
    )

    await wrapper.generate_with_usage("hello", tenant_id="tenant-a", max_output_tokens=8)

    state = conn.rows[("tenant-a", "budget-session", "subject-a")]["metadata"]["agent_budget"]
    assert provider.calls == 1
    assert state["used_cost"] > 0
    assert state["reserved_cost"] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_budgeted_provider_allows_zero_cost_only_for_local_ollama() -> None:
    provider = _UsageProvider(provider_name="ollama", base_url="http://127.0.0.1:11435")
    wrapper, provider, conn = _budgeted(
        config=_config(rag_budget_max_cost_per_session=0.01),
        provider=provider,
    )

    await wrapper.generate_with_usage("hello", tenant_id="tenant-a", max_output_tokens=8)

    state = conn.rows[("tenant-a", "budget-session", "subject-a")]["metadata"]["agent_budget"]
    assert provider.calls == 1
    assert state["used_cost"] == 0.0


@pytest.mark.asyncio
async def test_budgeted_provider_rejects_private_openai_proxy_without_pricing() -> None:
    provider = _UsageProvider(base_url="http://10.0.0.5:8080/v1")
    wrapper, provider, _conn = _budgeted(
        config=_config(rag_budget_max_cost_per_session=0.01),
        provider=provider,
    )

    with pytest.raises(BudgetedProviderError) as exc:
        await wrapper.generate_with_usage("hello", tenant_id="tenant-a", max_output_tokens=8)

    assert exc.value.code == "missing_pricing"
    assert provider.calls == 0


@pytest.mark.asyncio
async def test_budgeted_provider_rejects_missing_usage_method_before_reserve() -> None:
    class NoUsageProvider:
        model = "unit-llm"
        base_url = "http://127.0.0.1:11435"

    conn = _FakeConn()
    conn.rows[("tenant-a", "budget-session", "subject-a")] = {"metadata": {}}
    service = SessionBudgetService(_FakePool(conn), _config())
    with pytest.raises(BudgetedProviderError) as exc:
        BudgetedLLMProvider(
            NoUsageProvider(),  # type: ignore[arg-type]
            service,
            _config(),
            tenant_id="tenant-a",
            subject_id="subject-a",
            budget_session_id="budget-session",
        )
    assert exc.value.code == "usage_unavailable"
    assert conn.update_count == 0


@pytest.mark.asyncio
async def test_budgeted_provider_forwards_close() -> None:
    wrapper, provider, _conn = _budgeted()

    await wrapper.close()

    assert provider.closed is True


@pytest.mark.asyncio
async def test_budgeted_provider_rejects_tenant_mismatch() -> None:
    wrapper, provider, _conn = _budgeted()

    with pytest.raises(BudgetedProviderError) as exc:
        await wrapper.generate_with_usage("hello", tenant_id="tenant-b", max_output_tokens=8)

    assert exc.value.code == "tenant_mismatch"
    assert provider.calls == 0


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_postgres_budgeted_provider_reserves_and_finalizes_with_runtime_user() -> None:
    dsn = os.environ.get("THR_SESSION_BUDGET_DATABASE_URL")
    if not dsn:
        pytest.skip(
            "set THR_SESSION_BUDGET_DATABASE_URL to run durable PostgreSQL budgeted provider test"
        )
    if ":55439" not in dsn:
        pytest.skip("budgeted provider live test only runs against the synthetic 55439 database")

    import asyncpg

    tenant_id = f"budget-provider-{uuid4()}"
    session_id = f"session-{uuid4()}"
    subject_id = f"subject-{uuid4()}"
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    try:
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                await conn.execute("SELECT set_config('app.auth_session_id', $1, true)", session_id)
                await conn.execute(
                    """
                    INSERT INTO rag_session_state (session_id, tenant_id, subject_id, state, metadata)
                    VALUES ($1, $2, $3, '{}'::jsonb, '{}'::jsonb)
                    """,
                    session_id,
                    tenant_id,
                    subject_id,
                )
        service = SessionBudgetService(pool, _config())
        provider = _UsageProvider()
        wrapper = BudgetedLLMProvider(
            provider,
            service,
            _config(),
            tenant_id=tenant_id,
            subject_id=subject_id,
            budget_session_id=session_id,
            provider_name=provider.provider_name,
        )

        result = await wrapper.generate_with_usage(
            "pg hello", tenant_id=tenant_id, max_output_tokens=8
        )
        assert result.usage.total_tokens == 5

        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                await conn.execute("SELECT set_config('app.auth_session_id', $1, true)", session_id)
                row = await conn.fetchrow(
                    "SELECT metadata FROM rag_session_state WHERE tenant_id=$1 AND session_id=$2",
                    tenant_id,
                    session_id,
                )
        assert row is not None
        raw_metadata = row["metadata"]
        metadata = (
            json.loads(raw_metadata)
            if isinstance(raw_metadata, str)
            else cast(Mapping[str, Any], raw_metadata)
        )
        assert metadata["agent_budget"]["used_tokens"] == 5
        assert metadata["agent_budget"]["reserved_tokens"] == 0
    finally:
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                await conn.execute("SELECT set_config('app.auth_session_id', $1, true)", session_id)
                await conn.execute("DELETE FROM rag_audit_events WHERE tenant_id = $1", tenant_id)
                await conn.execute(
                    "DELETE FROM rag_session_state WHERE tenant_id = $1 AND session_id = $2",
                    tenant_id,
                    session_id,
                )
        await pool.close()


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_postgres_budgeted_provider_same_invocation_runs_one_provider_call() -> None:
    dsn = os.environ.get("THR_SESSION_BUDGET_DATABASE_URL")
    if not dsn:
        pytest.skip(
            "set THR_SESSION_BUDGET_DATABASE_URL to run durable PostgreSQL budgeted provider test"
        )
    if ":55439" not in dsn:
        pytest.skip("budgeted provider live test only runs against the synthetic 55439 database")

    import asyncpg

    class BlockingProvider(_UsageProvider):
        def __init__(self) -> None:
            super().__init__()
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def generate_with_usage(
            self,
            prompt: str,
            *,
            tenant_id: str,
            context: Sequence[str] = (),
            max_output_tokens: int,
        ) -> LLMGenerationResult:
            self.calls += 1
            self.started.set()
            await self.release.wait()
            return LLMGenerationResult(
                text=f"answer:{prompt}:{tenant_id}:{len(context)}:{max_output_tokens}",
                usage=LLMGenerationUsage(
                    prompt_tokens=3,
                    completion_tokens=2,
                    total_tokens=5,
                    model=self.model,
                    provider=self.provider_name,
                ),
            )

    tenant_id = f"budget-provider-{uuid4()}"
    session_id = f"session-{uuid4()}"
    subject_id = f"subject-{uuid4()}"
    pool = await asyncpg.create_pool(dsn, min_size=2, max_size=2)
    try:
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                await conn.execute("SELECT set_config('app.auth_session_id', $1, true)", session_id)
                await conn.execute(
                    """
                    INSERT INTO rag_session_state (session_id, tenant_id, subject_id, state, metadata)
                    VALUES ($1, $2, $3, '{}'::jsonb, '{}'::jsonb)
                    """,
                    session_id,
                    tenant_id,
                    subject_id,
                )
        service = SessionBudgetService(pool, _config())
        provider = BlockingProvider()
        wrapper = BudgetedLLMProvider(
            provider,
            service,
            _config(),
            tenant_id=tenant_id,
            subject_id=subject_id,
            budget_session_id=session_id,
            provider_name=provider.provider_name,
        )

        first = asyncio.create_task(
            wrapper.generate_with_usage(
                "pg same invocation",
                tenant_id=tenant_id,
                max_output_tokens=8,
                invocation_id="same-job-step",
            )
        )
        await provider.started.wait()
        with pytest.raises(BudgetedProviderError) as duplicate:
            await wrapper.generate_with_usage(
                "pg same invocation",
                tenant_id=tenant_id,
                max_output_tokens=8,
                invocation_id="same-job-step",
            )
        provider.release.set()
        await first

        assert duplicate.value.code == "reservation_pending"
        assert provider.calls == 1
    finally:
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                await conn.execute("SELECT set_config('app.auth_session_id', $1, true)", session_id)
                await conn.execute("DELETE FROM rag_audit_events WHERE tenant_id = $1", tenant_id)
                await conn.execute(
                    "DELETE FROM rag_session_state WHERE tenant_id = $1 AND session_id = $2",
                    tenant_id,
                    session_id,
                )
        await pool.close()
