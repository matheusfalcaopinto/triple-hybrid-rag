from __future__ import annotations

import sys
import tomllib
import types
from collections.abc import AsyncIterator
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
        def __init__(self, message: str = "", response: object | None = None, body: object | None = None) -> None:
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
repair_json_output = structured_output_module.repair_json_output
validate_structured_output = structured_output_module.validate_structured_output
sys.modules["triple_hybrid_rag.core.structured_output"] = structured_output_module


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


def test_pyproject_exposes_instructor_as_optional_dependency_only() -> None:
    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    metadata = tomllib.loads(pyproject_path.read_text())
    dependencies = metadata["project"]["dependencies"]
    optional_dependencies = metadata["project"]["optional-dependencies"]

    assert not any(dependency.startswith("instructor") for dependency in dependencies)
    assert optional_dependencies["structured"] == ["instructor>=1.7.0"]
    assert "triple-hybrid-rag[ml,ocr,structured]" in optional_dependencies["full"]


@pytest.mark.asyncio
async def test_openai_compatible_provider_exposes_structured_output_seam(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    providers = _load_providers_module()
    fake_httpx = types.SimpleNamespace(AsyncClient=FakeHTTPAsyncClient)
    FakeHTTPAsyncClient.requests = []
    FakeHTTPAsyncClient.responses = [
        {
            "choices": [
                {"message": {"content": '{"title": "Provider", "tags": []}'}}
            ]
        },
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
    monkeypatch.setitem(sys.modules, "triple_hybrid_rag.core.structured_output", structured_output_module)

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
    assert second_payload["response_format"] == {"type": "json_object"}
    assert second_payload["metadata"] == {
        "tenant_id": "tenant-a",
        "structured_output_retry": 2,
    }
    messages = second_payload["messages"]
    assert isinstance(messages, list)
    assert messages[0] == {"role": "system", "content": "system context"}


def test_validate_structured_output_repairs_malformed_json() -> None:
    content = "Here is the object: ```json\n{title: 'Fixed', score: 0.9, tags: ['rag',],}\n```"

    answer = validate_structured_output(content, AnswerModel)

    assert answer == AnswerModel(title="Fixed", score=0.9, tags=["rag"])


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
    assert kwargs["response_format"] == {"type": "json_object"}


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
