from __future__ import annotations

import json
import os
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import TracebackType
from typing import Any, cast
from uuid import uuid4

import pytest

from triple_hybrid_rag.agents.budgeted_provider import BudgetedLLMProvider, BudgetedProviderError
from triple_hybrid_rag.agents.session_budget import (
    SessionBudgetError,
    SessionBudgetService,
    resolve_budget_session,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.ollama_adapter import OllamaAdapter

_DEFAULT_DSN = (
    "postgresql://thr_completion_login:thr_synthetic_runtime_only@127.0.0.1:55439/thr_completion"
)
_OLLAMA_BASE_URL = "http://127.0.0.1:11435"
_OLLAMA_MODEL = "gemma3:270m-it-qat"
_ARTIFACT_PATH = Path(".sisyphus/evidence/rootbasebudget-real.json")


def _live_enabled() -> bool:
    return os.environ.get("THR_BUDGETED_PROVIDER_LIVE") == "1"


def _dsn() -> str:
    return os.environ.get("THR_SESSION_BUDGET_DATABASE_URL", _DEFAULT_DSN)


def _config(**overrides: Any) -> RAGConfig:
    values: dict[str, Any] = {
        "_env_file": None,
        "rag_config_toml_path": "",
        "rag_budget_enforcer_enabled": True,
        "rag_budget_max_tokens_per_session": 4096,
        "rag_budget_max_cost_per_session": 0.01,
        "rag_ollama_base_url": _OLLAMA_BASE_URL,
        "rag_ollama_model": _OLLAMA_MODEL,
        "rag_ollama_timeout": 120.0,
        "rag_ollama_embed_model": "mxbai-embed-large:latest",
    }
    values.update(overrides)
    return cast(RAGConfig, cast(Any, RAGConfig)(**values))


class CountingHTTPClient:
    chat_calls = 0
    total_calls = 0
    requests: list[dict[str, Any]] = []

    def __init__(self, **kwargs: Any) -> None:
        import httpx

        self._client = httpx.AsyncClient(**kwargs)

    async def __aenter__(self) -> CountingHTTPClient:
        await self._client.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self._client.__aexit__(exc_type, exc, tb)

    async def post(self, url: str, **kwargs: Any) -> Any:
        type(self).total_calls += 1
        if url.endswith("/api/chat"):
            type(self).chat_calls += 1
        type(self).requests.append({"method": "POST", "url": url})
        return await self._client.post(url, **kwargs)

    async def get(self, url: str, **kwargs: Any) -> Any:
        type(self).total_calls += 1
        type(self).requests.append({"method": "GET", "url": url})
        return await self._client.get(url, **kwargs)

    @classmethod
    def reset(cls) -> None:
        cls.chat_calls = 0
        cls.total_calls = 0
        cls.requests = []


async def _insert_auth_session(
    pool: Any, *, tenant_id: str, session_id: str, subject_id: str
) -> None:
    expires_at = datetime.now(UTC) + timedelta(hours=1)
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
            await conn.execute("SELECT set_config('app.auth_session_id', $1, true)", session_id)
            await conn.execute(
                """
                INSERT INTO rag_session_state (session_id, tenant_id, subject_id, state, metadata, expires_at)
                VALUES ($1, $2, $3, '{}'::jsonb, '{}'::jsonb, $4)
                """,
                session_id,
                tenant_id,
                subject_id,
                expires_at,
            )


async def _delete_session(pool: Any, *, tenant_id: str, session_id: str) -> None:
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
            await conn.execute("SELECT set_config('app.auth_session_id', $1, true)", session_id)
            await conn.execute(
                "DELETE FROM rag_session_state WHERE tenant_id = $1 AND session_id = $2",
                tenant_id,
                session_id,
            )


async def _status_metadata(pool: Any, *, tenant_id: str, session_id: str) -> Mapping[str, Any]:
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
            await conn.execute("SELECT set_config('app.auth_session_id', $1, true)", session_id)
            row = await conn.fetchrow(
                "SELECT metadata FROM rag_session_state WHERE tenant_id = $1 AND session_id = $2",
                tenant_id,
                session_id,
            )
    assert row is not None
    raw_metadata = row["metadata"]
    metadata = json.loads(raw_metadata) if isinstance(raw_metadata, str) else raw_metadata
    assert isinstance(metadata, Mapping)
    return metadata


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_real_ollama_budgeted_provider_replays_after_restart_and_blocks_before_effect() -> (
    None
):
    if not _live_enabled():
        pytest.skip("set THR_BUDGETED_PROVIDER_LIVE=1 to run real Ollama budget proof")
    if ":55439" not in _dsn():
        pytest.skip("real budget proof is scoped to the synthetic PostgreSQL runtime on 55439")

    import asyncpg

    CountingHTTPClient.reset()
    config = _config()
    login_tenant = f"budget-proof-login-{uuid4()}"
    tenant_id = f"budget-proof-tenant-{uuid4()}"
    blocked_tenant = f"budget-proof-blocked-{uuid4()}"
    different_tenant = f"budget-proof-other-{uuid4()}"
    auth_session_id = f"auth-{uuid4()}"
    blocked_auth_session_id = f"auth-blocked-{uuid4()}"
    auth_subject = "budget-proof@example.invalid"
    runtime_subject = f"user-{uuid4()}"
    invocation_id = f"invocation-{uuid4()}"
    prompt = "Synthetic budget proof. Reply with two words: budget ok"
    pool = await asyncpg.create_pool(_dsn(), min_size=1, max_size=2)
    binding_session_id = ""
    blocked_session_id = ""
    artifact: dict[str, Any] = {
        "schema_version": 1,
        "scope": "synthetic-local-budget-proof",
        "created_at": datetime.now(UTC).isoformat(),
        "model": _OLLAMA_MODEL,
        "provider": "ollama",
        "ollama_base_url": _OLLAMA_BASE_URL,
        "postgres_scope": "127.0.0.1:55439/thr_completion",
        "text_recorded": False,
    }
    try:
        await _insert_auth_session(
            pool, tenant_id=login_tenant, session_id=auth_session_id, subject_id=auth_subject
        )
        binding = await resolve_budget_session(
            pool,
            config,
            tenant_id=tenant_id,
            subject_id=runtime_subject,
            auth_session_id=auth_session_id,
            authenticated_subject_id=auth_subject,
        )
        binding_session_id = binding.budget_session_id
        adapter = OllamaAdapter(
            config,
            base_url=_OLLAMA_BASE_URL,
            model=_OLLAMA_MODEL,
            http_client_factory=CountingHTTPClient,
        )
        wrapper = BudgetedLLMProvider(
            adapter,
            SessionBudgetService(pool, config),
            config,
            tenant_id=tenant_id,
            subject_id=runtime_subject,
            budget_session_id=binding.budget_session_id,
            provider_name="ollama",
        )

        result = await wrapper.generate_with_usage(
            prompt,
            tenant_id=tenant_id,
            max_output_tokens=12,
            invocation_id=invocation_id,
        )
        assert result.text.strip()
        assert result.usage.prompt_tokens > 0
        assert result.usage.completion_tokens > 0
        assert result.usage.total_tokens > 0
        assert CountingHTTPClient.chat_calls == 1
        status = await SessionBudgetService(pool, config).status(
            session_id=binding.budget_session_id,
            tenant_id=tenant_id,
            subject_id=runtime_subject,
        )
        assert status.used_tokens == result.usage.total_tokens
        assert status.used_cost == 0.0
        assert status.reserved_tokens == 0
        metadata = await _status_metadata(
            pool, tenant_id=tenant_id, session_id=binding.budget_session_id
        )
        reservation = next(iter(metadata["agent_budget"]["reservations"].values()))
        assert reservation["status"] == "finalized"
        assert reservation["replay_result"]["usage"]["total_tokens"] == result.usage.total_tokens

        await pool.close()
        pool = await asyncpg.create_pool(_dsn(), min_size=1, max_size=2)
        restarted_binding = await resolve_budget_session(
            pool,
            config,
            tenant_id=tenant_id,
            subject_id=runtime_subject,
            auth_session_id=auth_session_id,
            authenticated_subject_id=auth_subject,
        )
        restarted_adapter = OllamaAdapter(
            config,
            base_url=_OLLAMA_BASE_URL,
            model=_OLLAMA_MODEL,
            http_client_factory=CountingHTTPClient,
        )
        restarted_wrapper = BudgetedLLMProvider(
            restarted_adapter,
            SessionBudgetService(pool, config),
            config,
            tenant_id=tenant_id,
            subject_id=runtime_subject,
            budget_session_id=restarted_binding.budget_session_id,
            provider_name="ollama",
        )
        replayed = await restarted_wrapper.generate_with_usage(
            prompt,
            tenant_id=tenant_id,
            max_output_tokens=12,
            invocation_id=invocation_id,
        )
        assert replayed.text == result.text
        assert replayed.usage == result.usage
        assert CountingHTTPClient.chat_calls == 1

        with pytest.raises(SessionBudgetError) as wrong_tenant:
            await SessionBudgetService(pool, config).status(
                session_id=binding.budget_session_id,
                tenant_id=different_tenant,
                subject_id=runtime_subject,
            )
        assert wrong_tenant.value.code == "session_not_found"

        await _insert_auth_session(
            pool,
            tenant_id=login_tenant,
            session_id=blocked_auth_session_id,
            subject_id=auth_subject,
        )
        blocked_binding = await resolve_budget_session(
            pool,
            _config(rag_budget_max_tokens_per_session=1),
            tenant_id=blocked_tenant,
            subject_id=runtime_subject,
            auth_session_id=blocked_auth_session_id,
            authenticated_subject_id=auth_subject,
        )
        blocked_session_id = blocked_binding.budget_session_id
        blocked_wrapper = BudgetedLLMProvider(
            OllamaAdapter(
                _config(rag_budget_max_tokens_per_session=1),
                base_url=_OLLAMA_BASE_URL,
                model=_OLLAMA_MODEL,
                http_client_factory=CountingHTTPClient,
            ),
            SessionBudgetService(pool, _config(rag_budget_max_tokens_per_session=1)),
            _config(rag_budget_max_tokens_per_session=1),
            tenant_id=blocked_tenant,
            subject_id=runtime_subject,
            budget_session_id=blocked_binding.budget_session_id,
            provider_name="ollama",
        )
        calls_before_block = CountingHTTPClient.chat_calls
        with pytest.raises(BudgetedProviderError) as blocked:
            await blocked_wrapper.generate_with_usage(
                prompt,
                tenant_id=blocked_tenant,
                max_output_tokens=12,
                invocation_id=f"blocked-{uuid4()}",
            )
        assert blocked.value.code == "budget_exceeded"
        assert CountingHTTPClient.chat_calls == calls_before_block

        artifact.update(
            {
                "tenant_id": tenant_id,
                "blocked_tenant_id": blocked_tenant,
                "budget_session_id_prefix": binding.budget_session_id[:16],
                "http_chat_calls": CountingHTTPClient.chat_calls,
                "first_call_prompt_tokens": result.usage.prompt_tokens,
                "first_call_completion_tokens": result.usage.completion_tokens,
                "first_call_total_tokens": result.usage.total_tokens,
                "status_used_tokens": status.used_tokens,
                "status_reserved_tokens": status.reserved_tokens,
                "status_used_cost": status.used_cost,
                "replay_added_http_calls": 0,
                "different_tenant_status": wrong_tenant.value.code,
                "blocked_before_effect": True,
            }
        )
        _ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
        _ARTIFACT_PATH.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    finally:
        if not pool._closed:
            for cleanup_tenant, cleanup_session in (
                (tenant_id, binding_session_id),
                (blocked_tenant, blocked_session_id),
                (login_tenant, auth_session_id),
                (login_tenant, blocked_auth_session_id),
            ):
                if cleanup_session:
                    await _delete_session(
                        pool, tenant_id=cleanup_tenant, session_id=cleanup_session
                    )
            await pool.close()
