"""QueryPlanner local_vrag binding and wire-header regressions."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import h11
import httpx
import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.query_planner import QueryPlanner


@pytest.fixture(autouse=True)
def isolate_planner_model_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    # Importing the dashboard may populate this process from the workspace .env.
    monkeypatch.delenv("RAG_QUERY_PLANNER_MODEL", raising=False)


def _planner_response(request: httpx.Request) -> httpx.Response:
    payload = json.loads(request.content)
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "keywords": ["local", "planner"],
                                "semantic_query_text": "local planner semantic",
                                "requires_graph": False,
                                "cypher_query": None,
                                "intent": "factual",
                                "weights": {"lexical": 0.7, "semantic": 0.8, "graph": 0.0},
                                "seen_model": payload["model"],
                            }
                        )
                    }
                }
            ]
        },
        request=request,
    )


@pytest.mark.asyncio
async def test_local_vrag_planner_uses_local_model_and_omits_empty_auth_header() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        payload = json.loads(request.content)
        assert payload["model"] == "tenant-local-model"
        return _planner_response(request)

    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_query_planner_enabled=True,
        rag_llm_provider="local_vrag",
        openai_api_key="cloud-secret-must-not-be-used",
        openai_base_url="http://127.0.0.1:18087/v1",
        local_vrag_llm_model="tenant-local-model",
    )
    planner = QueryPlanner(config)
    planner._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    try:
        plan = await planner.plan("local planner route")
    finally:
        await planner.close()

    assert len(requests) == 1
    assert requests[0].url == "http://127.0.0.1:18087/v1/chat/completions"
    assert "authorization" not in requests[0].headers
    assert plan.keywords == ["local", "planner"]
    assert plan.intent == "factual"


@pytest.mark.asyncio
async def test_local_vrag_preserves_explicit_query_planner_model_without_auth_header() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        payload = json.loads(request.content)
        assert payload["model"] == "explicit-planner-model"
        return _planner_response(request)

    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_query_planner_enabled=True,
        rag_llm_provider="local_vrag",
        openai_api_key="cloud-secret-must-not-be-used",
        openai_base_url="http://127.0.0.1:18087/v1",
        local_vrag_llm_model="tenant-local-model",
        rag_query_planner_model="explicit-planner-model",
    )
    planner = QueryPlanner(config)
    planner._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    try:
        plan = await planner.plan("local planner explicit model")
    finally:
        await planner.close()

    assert len(requests) == 1
    assert "authorization" not in requests[0].headers
    assert plan.keywords == ["local", "planner"]


@pytest.mark.asyncio
async def test_openai_and_ollama_planner_keep_nonempty_authorization_headers() -> None:
    observed: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        observed.append(request.headers.get("authorization"))
        return _planner_response(request)

    for config in (
        RAGConfig(
            _env_file=None,
            rag_config_toml_path="",
            rag_query_planner_enabled=True,
            rag_llm_provider="openai",
            openai_api_key="openai-key",
            openai_base_url="https://planner.example/v1",
        ),
        RAGConfig(
            _env_file=None,
            rag_config_toml_path="",
            rag_query_planner_enabled=True,
            rag_llm_provider="ollama",
            rag_ollama_base_url="http://127.0.0.1:11435",
            rag_ollama_model="qwen2.5:1.5b",
        ),
    ):
        planner = QueryPlanner(config)
        planner._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            await planner.plan("authorized planner route")
        finally:
            await planner.close()

    assert observed == ["Bearer openai-key", "Bearer ollama"]


def test_h11_rejects_trailing_space_authorization_header_value() -> None:
    conn = h11.Connection(h11.CLIENT)

    with pytest.raises(h11.LocalProtocolError):
        conn.send(
            h11.Request(
                method=b"POST",
                target=b"/v1/chat/completions",
                headers=[
                    (b"host", b"127.0.0.1"),
                    (b"content-type", b"application/json"),
                    (b"authorization", b"Bearer "),
                ],
            )
        )


class _PlannerHandler(BaseHTTPRequestHandler):
    seen: list[dict[str, Any]] = []

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
        body = self.rfile.read(int(self.headers.get("content-length", "0")))
        payload = json.loads(body)
        self.__class__.seen.append(
            {
                "path": self.path,
                "authorization": self.headers.get("authorization"),
                "payload": payload,
            }
        )
        response = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "keywords": ["loopback", "planner"],
                                "semantic_query_text": "loopback semantic",
                                "requires_graph": False,
                                "cypher_query": None,
                                "intent": "factual",
                                "weights": {"lexical": 0.7, "semantic": 0.8, "graph": 0.0},
                            }
                        )
                    }
                }
            ]
        }
        encoded = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib name
        return


@pytest.mark.asyncio
async def test_local_vrag_empty_key_is_valid_on_real_loopback_http_transport(
    request: pytest.FixtureRequest,
) -> None:
    if request.config.getoption("block_network", default=False):
        pytest.skip("real loopback HTTP transport is disabled by --block-network")

    _PlannerHandler.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _PlannerHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        config = RAGConfig(
            _env_file=None,
            rag_config_toml_path="",
            rag_query_planner_enabled=True,
            rag_llm_provider="local_vrag",
            openai_api_key="",
            openai_base_url=f"http://127.0.0.1:{server.server_port}/v1",
            local_vrag_llm_model="tenant-loopback-model",
        )
        planner = QueryPlanner(config)
        try:
            plan = await planner.plan("loopback local planner")
        finally:
            await planner.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert plan.keywords == ["loopback", "planner"]
    assert _PlannerHandler.seen == [
        {
            "path": "/v1/chat/completions",
            "authorization": None,
            "payload": {
                "model": "tenant-loopback-model",
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a query planning assistant. Output only valid JSON.",
                    },
                    {
                        "role": "user",
                        "content": _PlannerHandler.seen[0]["payload"]["messages"][1]["content"],
                    },
                ],
                "temperature": config.rag_query_planner_temperature,
                "max_tokens": 500,
                "response_format": {"type": "json_object"},
            },
        }
    ]
