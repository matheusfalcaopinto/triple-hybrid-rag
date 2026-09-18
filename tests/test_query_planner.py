"""Tests for QueryPlanner module."""

from __future__ import annotations

import json

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.query_planner import QueryPlanner


def test_simple_plan_creates_valid_query_plan() -> None:
    config = RAGConfig(rag_query_planner_enabled=False)
    planner = QueryPlanner(config)

    plan = planner._simple_plan("What is the refund policy?")

    assert plan.original_query == "What is the refund policy?"
    assert "refund" in plan.keywords or "policy" in plan.keywords
    assert plan.semantic_query_text == "What is the refund policy?"
    assert plan.requires_graph is False


@pytest.mark.asyncio
async def test_plan_falls_back_to_simple_when_disabled() -> None:
    config = RAGConfig(rag_query_planner_enabled=False)
    planner = QueryPlanner(config)

    plan = await planner.plan("How do I return an item?")

    assert plan.original_query == "How do I return an item?"
    assert plan.semantic_query_text == "How do I return an item?"
    assert isinstance(plan.keywords, list)


@pytest.mark.asyncio
async def test_plan_falls_back_on_api_error(monkeypatch: pytest.MonkeyPatch) -> None:
    config = RAGConfig(
        rag_query_planner_enabled=True,
        rag_llm_provider="openai",
        openai_api_key="test",
        openai_base_url="http://bad-url:9999/v1",
    )
    planner = QueryPlanner(config)

    plan = await planner.plan("test query")

    # Should have fallen back to simple plan
    assert plan.original_query == "test query"
    assert plan.semantic_query_text == "test query"


@pytest.mark.asyncio
async def test_gpt_plan_posts_prompt_with_json_schema_and_braced_query() -> None:
    import httpx

    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        payload = json.loads(request.content)
        user_prompt = payload["messages"][1]["content"]
        assert '"keywords": ["keyword1", "keyword2"]' in user_prompt
        assert "Find {literal} refund policy" in user_prompt
        assert payload["response_format"] == {"type": "json_object"}
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "keywords": ["planned", "refund"],
                                    "semantic_query_text": "planned semantic query",
                                    "requires_graph": True,
                                    "cypher_query": "MATCH (e:Entity) RETURN e",
                                    "intent": "relational",
                                    "weights": {"lexical": 0.2, "semantic": 0.3, "graph": 0.9},
                                }
                            )
                        }
                    }
                ]
            },
            request=request,
        )

    config = RAGConfig(
        rag_query_planner_enabled=True,
        rag_llm_provider="openai",
        openai_api_key="test-key",
        openai_base_url="https://planner.example/v1",
    )
    planner = QueryPlanner(config)
    planner._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    try:
        plan = await planner.plan("Find {literal} refund policy")
    finally:
        await planner.close()

    assert len(requests) == 1
    assert requests[0].url == "https://planner.example/v1/chat/completions"
    assert requests[0].headers["authorization"] == "Bearer test-key"
    assert plan.keywords == ["planned", "refund"]
    assert plan.semantic_query_text == "planned semantic query"
    assert plan.requires_graph is True
    assert plan.cypher_query == "MATCH (e:Entity) RETURN e"
    assert plan.intent == "relational"


@pytest.mark.asyncio
async def test_plan_falls_back_to_simple_on_malformed_model_json() -> None:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "not json at all"}}]},
            request=request,
        )

    config = RAGConfig(
        rag_query_planner_enabled=True,
        rag_llm_provider="openai",
        openai_api_key="test-key",
        openai_base_url="https://planner.example/v1",
    )
    planner = QueryPlanner(config)
    planner._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    try:
        plan = await planner.plan("test query")
    finally:
        await planner.close()

    assert plan.original_query == "test query"
    assert plan.semantic_query_text == "test query"
    assert plan.keywords == ["test", "query"]
    assert plan.requires_graph is False


def test_parse_json_extracts_full_prose_wrapped_nested_plan() -> None:
    planner = QueryPlanner(RAGConfig(rag_query_planner_enabled=False))

    parsed = planner._parse_json(
        "Here is the plan:\n```json\n"
        '{"keywords":["refund"],"semantic_query_text":"refund policy",'
        '"requires_graph":false,"cypher_query":null,"intent":"factual",'
        '"weights":{"lexical":0.2,"semantic":0.8,"graph":0.0}}'
        "\n```"
    )

    assert parsed["keywords"] == ["refund"]
    assert parsed["weights"] == {"lexical": 0.2, "semantic": 0.8, "graph": 0.0}


def test_parse_json_extracts_balanced_object_instead_of_inner_nested_object() -> None:
    planner = QueryPlanner(RAGConfig(rag_query_planner_enabled=False))

    parsed = planner._parse_json(
        "Planner output follows: "
        '{"keywords":["refund"],"weights":{"lexical":0.2,"semantic":0.8,"graph":0.0}} '
        "done"
    )

    assert parsed == {
        "keywords": ["refund"],
        "weights": {"lexical": 0.2, "semantic": 0.8, "graph": 0.0},
    }


def test_parse_json_handles_escaped_braces_inside_strings() -> None:
    planner = QueryPlanner(RAGConfig(rag_query_planner_enabled=False))

    parsed = planner._parse_json(
        'Result: {"keywords":["refund"],"semantic_query_text":"literal {brace} kept",'
        '"weights":{"lexical":0.2,"semantic":0.8,"graph":0.0}} trailing'
    )

    assert parsed["semantic_query_text"] == "literal {brace} kept"
    assert parsed["weights"] == {"lexical": 0.2, "semantic": 0.8, "graph": 0.0}


def test_parse_json_rejects_truncated_outer_plan_without_falling_to_inner_object() -> None:
    planner = QueryPlanner(RAGConfig(rag_query_planner_enabled=False))

    parsed = planner._parse_json(
        '{"keywords":["refund"],"weights":{"lexical":0.2,"semantic":0.8,"graph":0.0}'
    )

    assert parsed == {}


def test_plan_data_rejects_objects_without_plan_fields() -> None:
    planner = QueryPlanner(RAGConfig(rag_query_planner_enabled=False))
    with pytest.raises(ValueError, match="no plan fields"):
        planner._validate_plan_data({"lexical": 0.2, "semantic": 0.8, "graph": 0.0})


@pytest.mark.parametrize(
    "plan_patch",
    [
        {"keywords": ["valid", 3]},
        {"semantic_query_text": ""},
        {"requires_graph": "false"},
        {"cypher_query": 42},
        {"intent": "factual|procedural|comparative|entity_lookup|relational"},
        {"weights": {"lexical": 0.2, "semantic": 0.8}},
        {"weights": {"lexical": 0.2, "semantic": 0.8, "graph": -1}},
        {"weights": {"lexical": 0.2, "semantic": 0.8, "graph": True}},
    ],
)
@pytest.mark.asyncio
async def test_plan_falls_back_to_simple_on_invalid_structured_fields(
    plan_patch: dict[str, object],
) -> None:
    import httpx

    response_plan: dict[str, object] = {
        "keywords": ["planned"],
        "semantic_query_text": "planned semantic",
        "requires_graph": False,
        "cypher_query": None,
        "intent": "factual",
        "weights": {"lexical": 0.2, "semantic": 0.8, "graph": 0.0},
    }
    response_plan.update(plan_patch)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(response_plan)}}]},
            request=request,
        )

    config = RAGConfig(
        rag_query_planner_enabled=True,
        rag_llm_provider="openai",
        openai_api_key="test-key",
        openai_base_url="https://planner.example/v1",
    )
    planner = QueryPlanner(config)
    planner._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    try:
        plan = await planner.plan("refund policy")
    finally:
        await planner.close()

    assert plan.keywords == ["refund", "policy"]
    assert plan.semantic_query_text == "refund policy"
    assert plan.intent == "general"


@pytest.mark.asyncio
async def test_gpt_plan_preserves_defaults_for_omitted_optional_fields() -> None:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps({"keywords": ["planned"]})}}]},
            request=request,
        )

    config = RAGConfig(
        rag_query_planner_enabled=True,
        rag_llm_provider="openai",
        openai_api_key="test-key",
        openai_base_url="https://planner.example/v1",
    )
    planner = QueryPlanner(config)
    planner._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    try:
        plan = await planner.plan("refund policy")
    finally:
        await planner.close()

    assert plan.keywords == ["planned"]
    assert plan.semantic_query_text == "refund policy"
    assert plan.requires_graph is False
    assert plan.cypher_query is None
    assert plan.intent == "general"
    assert plan.weights == {
        "lexical": config.rag_lexical_weight,
        "semantic": config.rag_semantic_weight,
        "graph": config.rag_graph_weight,
    }


@pytest.mark.asyncio
async def test_ollama_llm_provider_routes_planner_to_ollama_openai_endpoint() -> None:
    import httpx

    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        payload = json.loads(request.content)
        assert payload["model"] == "qwen2.5:1.5b"
        assert payload["response_format"] == {"type": "json_object"}
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "keywords": ["beacon", "velociraptor"],
                                    "semantic_query_text": "beacon answer evidence",
                                    "requires_graph": False,
                                    "cypher_query": None,
                                    "intent": "factual",
                                    "weights": {"lexical": 0.7, "semantic": 0.8, "graph": 0.0},
                                }
                            )
                        }
                    }
                ]
            },
            request=request,
        )

    config = RAGConfig(
        rag_query_planner_enabled=True,
        openai_api_key="cloud-secret-must-not-be-used",
        openai_base_url="https://api.deepseek.com/v1",
        rag_query_planner_model="deepseek-v4-flash",
        rag_llm_provider="ollama",
        rag_ollama_base_url="http://127.0.0.1:11435",
        rag_ollama_model="qwen2.5:1.5b",
    )
    planner = QueryPlanner(config)
    planner._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    try:
        plan = await planner.plan(
            'For beacon-mtyugla5, answer with the exact sentence "The answer beacon is cerulean velociraptor"'
        )
    finally:
        await planner.close()

    assert len(requests) == 1
    assert requests[0].url == "http://127.0.0.1:11435/v1/chat/completions"
    assert requests[0].headers["authorization"] == "Bearer ollama"
    assert plan.keywords == ["beacon", "velociraptor"]
    assert plan.intent == "factual"


def test_ollama_openai_base_url_normalizes_common_ollama_suffixes() -> None:
    planner = QueryPlanner(
        RAGConfig(
            rag_query_planner_enabled=False,
            rag_llm_provider="ollama",
            rag_ollama_base_url="http://127.0.0.1:11435/api",
        )
    )

    assert planner.api_base == "http://127.0.0.1:11435/v1"
    assert planner._ollama_openai_base_url("http://127.0.0.1:11435/v1/chat/completions") == (
        "http://127.0.0.1:11435/v1"
    )
