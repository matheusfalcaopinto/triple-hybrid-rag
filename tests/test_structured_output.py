from __future__ import annotations

import asyncio
import json
import sys
import tomllib
import types
from collections.abc import AsyncIterator, Mapping, Sequence
from importlib import util
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

if "openai" not in sys.modules:

    class OpenAIStub(types.ModuleType):
        APIStatusError: type[Exception] = Exception
        AsyncOpenAI: type[object] = object

    openai_stub = OpenAIStub("openai")

    class APIStatusError(Exception):
        def __init__(
            self, message: str = "", response: object | None = None, body: object | None = None
        ) -> None:
            super().__init__(message)
            self.message = message
            self.response = response
            self.body = body
            self.status_code = 400

    class AsyncOpenAI:
        pass

    openai_stub.APIStatusError = APIStatusError
    openai_stub.AsyncOpenAI = AsyncOpenAI
    sys.modules["openai"] = openai_stub


def _load_structured_output_module() -> types.ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "core"
        / "structured_output.py"
    )
    spec = util.spec_from_file_location("structured_output_for_tests", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_providers_module() -> types.ModuleType:
    module_path = Path(__file__).resolve().parents[1] / "src" / "triple_hybrid_rag" / "providers.py"
    spec = util.spec_from_file_location("providers_for_structured_output_tests", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


structured_output_module = _load_structured_output_module()
StructuredOutputError = structured_output_module.StructuredOutputError
StructuredOutputMixin = structured_output_module.StructuredOutputMixin
openai_json_schema_response_format = structured_output_module.openai_json_schema_response_format
validate_json_schema = structured_output_module.validate_json_schema
validate_json_schema_output = structured_output_module.validate_json_schema_output
repair_json_output = structured_output_module.repair_json_output
validate_structured_output = structured_output_module.validate_structured_output


class AnswerModel(BaseModel):
    title: str
    score: float
    tags: list[str]


class FakeStructuredGenerator(StructuredOutputMixin):
    def __init__(self, outputs: list[str]) -> None:
        super().__init__()
        self.outputs = outputs
        self.calls: list[dict[str, Any]] = []

    async def _call_structured_output_llm(
        self,
        prompt: str,
        *,
        response_model: type[BaseModel],
        attempt: int,
        previous_error: str | None,
    ) -> str:
        self.calls.append(
            {
                "prompt": prompt,
                "response_model": response_model,
                "attempt": attempt,
                "previous_error": previous_error,
            }
        )
        return self.outputs.pop(0)


class FakePartialGenerator(StructuredOutputMixin):
    def __init__(self, chunks: list[str]) -> None:
        super().__init__()
        self.chunks = chunks

    async def _stream_structured_output_llm(
        self,
        prompt: str,
        *,
        response_model: type[BaseModel],
    ) -> AsyncIterator[str]:
        for chunk in self.chunks:
            yield chunk


class FakeOpenAIMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeOpenAIChoice:
    def __init__(self, content: str) -> None:
        self.message = FakeOpenAIMessage(content)


class FakeOpenAIResponse:
    def __init__(self, content: str) -> None:
        self.choices = [FakeOpenAIChoice(content)]


class FakeChatCompletions:
    def __init__(self, content: str) -> None:
        self.content = content
        self.kwargs: dict[str, Any] | None = None

    async def create(self, **kwargs: Any) -> FakeOpenAIResponse:
        self.kwargs = kwargs
        return FakeOpenAIResponse(self.content)


class FakeChat:
    def __init__(self, content: str) -> None:
        self.completions = FakeChatCompletions(content)


class FakeOpenAIClient:
    def __init__(self, content: str) -> None:
        self.chat = FakeChat(content)


class FakeHTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, object]:
        return self.payload


class FakeHTTPAsyncClient:
    requests: list[dict[str, object]] = []
    responses: list[dict[str, object]] = []

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs

    async def __aenter__(self) -> FakeHTTPAsyncClient:
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None

    async def post(
        self,
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, object],
    ) -> FakeHTTPResponse:
        self.requests.append({"url": url, "headers": headers, "json": json})
        return FakeHTTPResponse(self.responses.pop(0))


class OpenAICompatibleGenerator(StructuredOutputMixin):
    def __init__(self, content: str) -> None:
        super().__init__()
        self.model = "local-vrag-chat"
        self._client = FakeOpenAIClient(content)


def test_structured_output_keeps_instructor_lazy_and_optional() -> None:
    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    metadata = tomllib.loads(pyproject_path.read_text())
    dependencies = metadata["project"]["dependencies"]
    optional_dependencies = metadata["project"]["optional-dependencies"]

    assert not any(dependency.startswith("instructor") for dependency in dependencies)
    optional_instructor_refs = [
        dependency
        for dependencies_group in optional_dependencies.values()
        for dependency in dependencies_group
        if dependency.startswith("instructor")
    ]
    assert len(optional_instructor_refs) <= 1
    assert "instructor" not in structured_output_module.__dict__


@pytest.mark.asyncio
async def test_openai_compatible_provider_exposes_structured_output_seam(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    providers = _load_providers_module()
    fake_httpx = types.SimpleNamespace(AsyncClient=FakeHTTPAsyncClient)
    FakeHTTPAsyncClient.requests = []
    FakeHTTPAsyncClient.responses = [
        {"choices": [{"message": {"content": '{"title": "Provider", "tags": []}'}}]},
        {
            "choices": [
                {
                    "message": {
                        "content": '{"title": "Provider", "score": 0.6, "tags": ["local_vrag"]}'
                    }
                }
            ]
        },
    ]
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)
    monkeypatch.setitem(
        sys.modules, "triple_hybrid_rag.core.structured_output", structured_output_module
    )

    registry = providers.build_default_provider_registry()
    config = providers.RAGConfig(
        _env_file=None,
        openai_base_url="https://localhost:8087/v1",
        local_vrag_llm_model="local-vrag-chat",
    )
    provider = providers.OpenAICompatibleLLMProvider(
        config,
        registry.capabilities_for(providers.FACTORY_LLM, "local_vrag"),
        base_url=config.openai_base_url,
        model=config.local_vrag_llm_model,
        api_key="",
    )

    answer = await provider.generate_structured(
        "summarize",
        AnswerModel,
        max_retries=2,
        tenant_id="tenant-a",
        context=("system context",),
    )

    assert answer == AnswerModel(title="Provider", score=0.6, tags=["local_vrag"])
    assert len(FakeHTTPAsyncClient.requests) == 2
    second_payload = FakeHTTPAsyncClient.requests[1]["json"]
    assert isinstance(second_payload, dict)
    assert second_payload["model"] == "local-vrag-chat"
    response_format = second_payload["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["schema"]["type"] == "object"
    assert second_payload["metadata"] == {
        "tenant_id": "tenant-a",
        "structured_output_retry": 2,
    }
    messages = second_payload["messages"]
    assert isinstance(messages, list)
    assert messages[0] == {"role": "system", "content": "system context"}


def test_validate_json_schema_rejects_external_refs_and_regex_patterns() -> None:
    with pytest.raises(StructuredOutputError, match="local references"):
        validate_json_schema({"type": "object", "$ref": "https://example.invalid/schema.json"})
    with pytest.raises(StructuredOutputError, match="unsupported keyword pattern"):
        validate_json_schema(
            {"type": "object", "properties": {"name": {"type": "string", "pattern": ".*"}}}
        )


def test_validate_json_schema_output_requires_object_and_schema_match() -> None:
    schema = {
        "type": "object",
        "properties": {"title": {"type": "string"}},
        "required": ["title"],
        "additionalProperties": False,
    }

    assert validate_json_schema_output('{"title": "Ok"}', schema) == {"title": "Ok"}
    with pytest.raises(StructuredOutputError, match="JSON object"):
        validate_json_schema_output('["not-object"]', schema)
    with pytest.raises(StructuredOutputError, match="did not match json_schema"):
        validate_json_schema_output('{"extra": true}', schema)


def test_validate_json_schema_output_repairs_fenced_and_wrapped_json() -> None:
    """Providers sometimes wrap JSON in fences or prose; the parser recovers it."""

    schema = {
        "type": "object",
        "properties": {"title": {"type": "string"}},
        "required": ["title"],
        "additionalProperties": False,
    }

    assert validate_json_schema_output('```json\n{"title": "Ok"}\n```', schema) == {"title": "Ok"}
    assert validate_json_schema_output('Resultado: {"title": "Ok"} fim.', schema) == {"title": "Ok"}
    assert validate_json_schema_output('{"title": "Ok"} trailing text', schema) == {"title": "Ok"}
    assert validate_json_schema_output('{"title": "Ok"}\n{"title": "Outro"}', schema) == {
        "title": "Ok"
    }
    with pytest.raises(StructuredOutputError, match="was not valid JSON"):
        validate_json_schema_output(".", schema)


def test_openai_json_schema_response_format_is_strict() -> None:
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}

    response_format = openai_json_schema_response_format(schema, name="Answer Model")

    assert response_format == {
        "type": "json_schema",
        "json_schema": {
            "name": "Answer_Model",
            "strict": True,
            "schema": schema,
        },
    }


@pytest.mark.asyncio
async def test_openai_compatible_provider_generate_json_schema_validates_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    providers = _load_providers_module()
    fake_httpx = types.SimpleNamespace(AsyncClient=FakeHTTPAsyncClient)
    FakeHTTPAsyncClient.requests = []
    FakeHTTPAsyncClient.responses = [
        {
            "choices": [
                {"message": {"content": '{"title": "Schema", "score": 0.9, "tags": ["strict"]}'}}
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9},
        }
    ]
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)
    monkeypatch.setitem(
        sys.modules, "triple_hybrid_rag.core.structured_output", structured_output_module
    )
    registry = providers.build_default_provider_registry()
    config = providers.RAGConfig(
        _env_file=None,
        openai_base_url="https://localhost:8087/v1",
        local_vrag_llm_model="local-vrag-chat",
    )
    provider = providers.OpenAICompatibleLLMProvider(
        config,
        registry.capabilities_for(providers.FACTORY_LLM, "local_vrag"),
        base_url=config.openai_base_url,
        model=config.local_vrag_llm_model,
        api_key="",
    )

    payload = await provider.generate_json_schema(
        "summarize", AnswerModel.model_json_schema(), tenant_id="tenant-a", max_output_tokens=32
    )

    assert payload == {"title": "Schema", "score": 0.9, "tags": ["strict"]}
    request_payload = FakeHTTPAsyncClient.requests[0]["json"]
    assert isinstance(request_payload, dict)
    assert request_payload["max_tokens"] == 32
    assert request_payload["response_format"]["type"] == "json_schema"
    assert request_payload["response_format"]["json_schema"]["strict"] is True


@pytest.mark.asyncio
async def test_openai_compatible_structured_context_is_per_invocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    providers = _load_providers_module()
    monkeypatch.setitem(
        sys.modules, "triple_hybrid_rag.core.structured_output", structured_output_module
    )
    registry = providers.build_default_provider_registry()
    config = providers.RAGConfig(_env_file=None, openai_base_url="https://localhost:8087/v1")

    class RaceProvider(providers.OpenAICompatibleLLMProvider):
        def __init__(self) -> None:
            super().__init__(
                config,
                registry.capabilities_for(providers.FACTORY_LLM, "local_vrag"),
                base_url=config.openai_base_url,
                model="local-vrag-chat",
                api_key="",
            )
            self.calls: list[tuple[str, tuple[str, ...]]] = []

        async def _generate_json_mode(
            self,
            prompt: str,
            tenant_id: str,
            context: Sequence[str],
            attempt: int,
            *,
            response_format: Mapping[str, Any],
        ) -> str:
            del prompt, attempt, response_format
            await asyncio.sleep(0)
            self.calls.append((tenant_id, tuple(context)))
            return '{"title": "' + tenant_id + '", "score": 1.0, "tags": []}'

    provider = RaceProvider()

    tenant_a, tenant_b = await asyncio.gather(
        provider.generate_structured(
            "summarize", AnswerModel, tenant_id="tenant-a", context=("a",)
        ),
        provider.generate_structured(
            "summarize", AnswerModel, tenant_id="tenant-b", context=("b",)
        ),
    )

    assert tenant_a.title == "tenant-a"
    assert tenant_b.title == "tenant-b"
    assert sorted(provider.calls) == [("tenant-a", ("a",)), ("tenant-b", ("b",))]


def test_validate_structured_output_repairs_malformed_json() -> None:
    content = "Here is the object: ```json\n{title: 'Fixed', score: 0.9, tags: ['rag',],}\n```"

    answer = validate_structured_output(content, AnswerModel)

    assert answer == AnswerModel(title="Fixed", score=0.9, tags=["rag"])


def test_repair_json_output_inserts_missing_member_commas() -> None:
    """MiniCPM5 sometimes omits commas between members; repair must recover it."""

    broken = '{"entities": [{"name": "X" "entity_type": "ORG"}], "relations": []}'

    assert json.loads(repair_json_output(broken)) == {
        "entities": [{"name": "X", "entity_type": "ORG"}],
        "relations": [],
    }
    missing_before_object = '{"entities": [{"name": "X"} {"name": "Y"}], "relations": []}'
    assert json.loads(repair_json_output(missing_before_object)) == {
        "entities": [{"name": "X"}, {"name": "Y"}],
        "relations": [],
    }
    missing_before_array = '{"entities": [] "relations": []}'
    assert json.loads(repair_json_output(missing_before_array)) == {
        "entities": [],
        "relations": [],
    }


def test_repair_json_output_rejects_unrepairable_text() -> None:
    with pytest.raises(StructuredOutputError, match="repairable JSON"):
        repair_json_output("not json at all")


@pytest.mark.asyncio
async def test_generate_structured_validates_first_successful_response() -> None:
    generator = FakeStructuredGenerator(
        ['{"title": "Direct", "score": 1.0, "tags": ["structured"]}']
    )

    answer = await generator.generate_structured("summarize", AnswerModel)

    assert answer.title == "Direct"
    assert generator.calls[0]["attempt"] == 1
    assert "Return only valid JSON" in generator.calls[0]["prompt"]


@pytest.mark.asyncio
async def test_generate_structured_retries_with_validation_feedback() -> None:
    generator = FakeStructuredGenerator(
        [
            '{"title": "Missing score", "tags": []}',
            '{"title": "Recovered", "score": 0.7, "tags": ["retry"]}',
        ]
    )

    answer = await generator.generate_structured("summarize", AnswerModel, max_retries=2)

    assert answer.title == "Recovered"
    assert len(generator.calls) == 2
    assert generator.calls[1]["previous_error"] is not None
    assert "previous response failed validation" in generator.calls[1]["prompt"]


@pytest.mark.asyncio
async def test_generate_structured_reports_retry_exhaustion() -> None:
    generator = FakeStructuredGenerator(['{"title": "Bad"}', '{"score": 0.1}'])

    with pytest.raises(StructuredOutputError, match="Failed to generate valid AnswerModel"):
        await generator.generate_structured("summarize", AnswerModel, max_retries=2)


@pytest.mark.asyncio
async def test_generate_structured_falls_back_when_instructor_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "instructor", None)
    generator = OpenAICompatibleGenerator(
        '{"title": "OpenAI compatible", "score": 0.8, "tags": ["local"]}'
    )

    answer = await generator.generate_structured("summarize", AnswerModel)

    assert answer.title == "OpenAI compatible"
    kwargs = generator._client.chat.completions.kwargs
    assert kwargs is not None
    assert kwargs["model"] == "local-vrag-chat"
    response_format = kwargs["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["schema"]["type"] == "object"


@pytest.mark.asyncio
async def test_generate_structured_uses_optional_instructor_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class InstructorCompletions:
        def __init__(self) -> None:
            self.kwargs: dict[str, Any] | None = None

        async def create(self, **kwargs: Any) -> AnswerModel:
            self.kwargs = kwargs
            return AnswerModel(title="Instructor", score=1.0, tags=["grammar"])

    class InstructorChat:
        def __init__(self) -> None:
            self.completions = InstructorCompletions()

    class InstructorClient:
        def __init__(self) -> None:
            self.chat = InstructorChat()

    instructor_client = InstructorClient()
    module = types.SimpleNamespace(from_openai=lambda client: instructor_client)
    monkeypatch.setitem(sys.modules, "instructor", module)
    generator = OpenAICompatibleGenerator("{}")

    answer = await generator.generate_structured("summarize", AnswerModel)

    assert answer.title == "Instructor"
    kwargs = instructor_client.chat.completions.kwargs
    assert kwargs is not None
    assert kwargs["response_model"] is AnswerModel


@pytest.mark.asyncio
async def test_generate_partial_yields_after_accumulated_stream_validates() -> None:
    generator = FakePartialGenerator(
        ['{"title": "Partial", ', '"score": 0.5, ', '"tags": ["stream"]}']
    )

    partials = [item async for item in generator.generate_partial("summarize", AnswerModel)]

    assert partials == [AnswerModel(title="Partial", score=0.5, tags=["stream"])]
