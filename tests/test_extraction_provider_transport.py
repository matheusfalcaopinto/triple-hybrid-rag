from __future__ import annotations

import sys
from collections.abc import Mapping
from types import ModuleType
from typing import Any, cast
from uuid import uuid4

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.extraction_profiles import resolve_extraction_profile
from triple_hybrid_rag.providers import OpenAICompatibleLLMProvider, create_llm_provider_for_profile


class _FakeHTTPResponse:
    def __init__(self, payload: Mapping[str, Any]) -> None:
        self._payload = dict(payload)

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Mapping[str, Any]:
        return self._payload


class _FakeHTTPAsyncClient:
    requests: list[dict[str, Any]] = []
    responses: list[_FakeHTTPResponse] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    async def __aenter__(self) -> _FakeHTTPAsyncClient:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None

    async def post(self, url: str, **kwargs: Any) -> _FakeHTTPResponse:
        self.requests.append({"url": url, "kwargs": kwargs, "client": self.kwargs})
        if not self.responses:
            raise AssertionError("fake HTTP response queue exhausted")
        return self.responses.pop(0)


class _Tx:
    async def __aenter__(self) -> _Tx:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _ProfileConn:
    def __init__(self, row: dict[str, Any]) -> None:
        self.row = row
        self.executed: list[tuple[str, tuple[Any, ...]]] = []

    async def execute(self, sql: str, *args: Any) -> str:
        self.executed.append((sql, args))
        return "OK"

    def transaction(self) -> _Tx:
        return _Tx()

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
        if "rag_llm_provider_profiles" not in sql:
            raise AssertionError(f"unexpected fetchrow SQL: {sql}")
        if str(args[0]) != str(self.row["tenant_id"]):
            return None
        if str(args[1]) != str(self.row["id"]):
            return None
        return dict(self.row)


class _Acquire:
    def __init__(self, conn: _ProfileConn) -> None:
        self.conn = conn

    async def __aenter__(self) -> _ProfileConn:
        return self.conn

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _ProfilePool:
    def __init__(self, row: dict[str, Any]) -> None:
        self.conn = _ProfileConn(row)

    def acquire(self, **_kwargs: Any) -> _Acquire:
        return _Acquire(self.conn)


def _config(**values: Any) -> RAGConfig:
    return cast(RAGConfig, cast(Any, RAGConfig)(_env_file=None, rag_config_toml_path="", **values))


def _install_fake_httpx(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_httpx = ModuleType("httpx")
    fake_httpx.AsyncClient = _FakeHTTPAsyncClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)
    _FakeHTTPAsyncClient.requests = []
    _FakeHTTPAsyncClient.responses = []


def _provider_response(content: str) -> _FakeHTTPResponse:
    return _FakeHTTPResponse({"choices": [{"message": {"content": content}}]})


def _schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }


@pytest.mark.asyncio
async def test_extraction_openai_profile_transport_overrides_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_httpx(monkeypatch)
    _FakeHTTPAsyncClient.responses = [_provider_response('<think>ignored</think>{"answer":"ok"}')]
    config = _config(
        openai_base_url="https://api.example.invalid/v1",
        openai_model="answer-chat",
        rag_runtime_provider_timeout_ms=120000,
    )
    provider = create_llm_provider_for_profile(
        provider_type="openai_compatible",
        provider_name="openai",
        model="chat_gguf_qwen3",
        base_url="https://local.example.invalid/v1",
        api_key=None,
        config=config,
        tenant_id="tenant-a",
        context_id="extraction:profile-a",
        profile_config={"send_metadata": False, "temperature": 0, "reasoning_format": "qwen3"},
    )

    assert isinstance(provider, OpenAICompatibleLLMProvider)
    result = await provider.generate_json_schema(
        "Extract graph facts", _schema(), tenant_id="tenant-a", max_output_tokens=64
    )

    assert result == {"answer": "ok"}
    request = _FakeHTTPAsyncClient.requests[0]
    assert request["client"]["timeout"] == 120.0
    payload = request["kwargs"]["json"]
    assert payload["model"] == "chat_gguf_qwen3"
    assert payload["temperature"] == 0.0
    assert "metadata" not in payload
    assert payload["messages"][-1] == {"role": "user", "content": "Extract graph facts\n/no_think"}
    assert payload["response_format"]["type"] == "json_schema"


@pytest.mark.asyncio
async def test_openai_compatible_defaults_still_send_metadata_without_profile_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_httpx(monkeypatch)
    _FakeHTTPAsyncClient.responses = [_provider_response('{"answer":"default"}')]
    config = _config(
        openai_base_url="https://api.example.invalid/v1",
        openai_model="answer-chat",
        rag_runtime_provider_timeout_ms=3000,
    )
    provider = create_llm_provider_for_profile(
        provider_type="openai_compatible",
        provider_name="openai",
        model="answer-chat",
        base_url="https://api.example.invalid/v1",
        api_key=None,
        config=config,
        tenant_id="tenant-a",
        context_id="answer:profile-a",
    )

    result = await cast(OpenAICompatibleLLMProvider, provider).generate_json_schema(
        "Answer normally", _schema(), tenant_id="tenant-a"
    )

    assert result == {"answer": "default"}
    payload = _FakeHTTPAsyncClient.requests[0]["kwargs"]["json"]
    assert payload["metadata"] == {"tenant_id": "tenant-a"}
    assert "temperature" not in payload
    assert payload["messages"][-1]["content"] == "Answer normally"


@pytest.mark.asyncio
async def test_plain_generate_strips_qwen_reasoning_envelope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_httpx(monkeypatch)
    _FakeHTTPAsyncClient.responses = [
        _provider_response("<think>rascunho interno</think>Resposta final [c1]")
    ]
    config = _config(openai_base_url="https://api.example.invalid/v1")
    provider = create_llm_provider_for_profile(
        provider_type="local_vrag",
        provider_name="local_vrag",
        model="openbmb/MiniCPM5-2B-GGUF",
        base_url="https://local.example.invalid/v1",
        api_key=None,
        config=config,
        tenant_id="tenant-a",
        context_id="answer:profile-a",
        profile_config={"send_metadata": False, "reasoning_format": "qwen3"},
    )

    text = await cast(OpenAICompatibleLLMProvider, provider).generate(
        "Responda", tenant_id="tenant-a", context=["Use o contexto."]
    )

    assert text == "Resposta final [c1]"
    payload = _FakeHTTPAsyncClient.requests[0]["kwargs"]["json"]
    assert "metadata" not in payload


@pytest.mark.asyncio
async def test_qwen_reasoning_unwrap_requires_well_formed_leading_envelope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_httpx(monkeypatch)
    _FakeHTTPAsyncClient.responses = [_provider_response('<think>unfinished {"answer":"bad"}')]
    config = _config(openai_base_url="https://api.example.invalid/v1")
    provider = create_llm_provider_for_profile(
        provider_type="openai_compatible",
        provider_name="openai",
        model="chat_gguf_qwen3",
        base_url="https://local.example.invalid/v1",
        api_key=None,
        config=config,
        tenant_id="tenant-a",
        context_id="extraction:profile-a",
        profile_config={"reasoning_format": "qwen3"},
    )

    with pytest.raises(ValueError, match="Incomplete Qwen reasoning envelope"):
        await cast(OpenAICompatibleLLMProvider, provider).generate_json_schema(
            "Extract graph facts", _schema(), tenant_id="tenant-a"
        )


@pytest.mark.asyncio
async def test_resolved_extraction_profile_uses_ner_timeout_without_enabling_answer_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile_id = uuid4()
    profile = {
        "id": profile_id,
        "tenant_id": "tenant-a",
        "provider_kind": "llm",
        "provider_type": "openai_compatible",
        "provider_name": "openai",
        "base_url": "https://local.example.invalid/v1",
        "model": "chat_gguf_qwen3",
        "has_api_key": False,
        "secret_ciphertext": None,
        "secret_updated_at": None,
        "config": {"send_metadata": False, "reasoning_format": "qwen3"},
        "readiness_payload": {},
    }
    captured: dict[str, Any] = {}

    def fake_factory(**kwargs: Any) -> object:
        captured.update(kwargs)

        class _StructuredProvider:
            async def generate_json_schema(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
                return {"entities": [], "relations": []}

        return _StructuredProvider()

    monkeypatch.setattr("triple_hybrid_rag.providers.create_llm_provider_for_profile", fake_factory)
    config = _config(
        rag_entity_extraction_enabled=False,
        rag_entity_extraction_profile_id=profile_id,
        rag_ner_timeout=120.0,
        rag_ner_temperature=0.0,
        rag_llm_provider="openai",
        rag_llm_profile_id="answer-profile-must-not-activate",
        rag_answer_model="answer-model-must-not-activate",
    )

    effective, provider, info = await resolve_extraction_profile(
        config, _ProfilePool(profile), "tenant-a", require_ready=False
    )

    assert provider is not None
    assert info["profile_id"] == str(profile_id)
    assert info["model"] == "chat_gguf_qwen3"
    assert effective.rag_runtime_provider_timeout_ms == 120000
    assert effective.rag_answer_timeout == 120.0
    assert effective.rag_entity_extraction_enabled is False
    assert effective.rag_ner_model == "chat_gguf_qwen3"
    assert captured["model"] == "chat_gguf_qwen3"
    assert captured["context_id"] == f"extraction:{profile_id}"
    assert captured["profile_config"] == {
        "send_metadata": False,
        "reasoning_format": "qwen3",
        "temperature": 0.0,
        "timeout": 120.0,
    }
    assert captured["config"].rag_runtime_provider_timeout_ms == 120000
    assert captured["config"].rag_entity_extraction_enabled is False
