"""Local Visual RAG clients use the executable ai-local JSON contracts."""

from __future__ import annotations

import base64
import json
from typing import Any

import httpx
import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.local_vrag_embedder import LocalVisualRAGEmbedder
from triple_hybrid_rag.core.local_vrag_ocr import LocalVisualRAGOCR
from triple_hybrid_rag.core.local_vrag_reranker import (
    LocalVisualRAGReranker,
    LocalVisualRAGRerankerError,
)

NEMOTRON_EMBED = "nvidia/llama-nemotron-embed-vl-1b-v2"
NEMOTRON_RERANK = "nvidia/llama-nemotron-rerank-vl-1b-v2"


def _config(**overrides: Any) -> RAGConfig:
    return RAGConfig(_env_file=None, **overrides)  # type: ignore[call-arg]


def _vector(first: float = 1.0, *, dimensions: int = 2048) -> list[float]:
    return [first, *([0.0] * (dimensions - 1))]


def _form_values(form: Any) -> dict[str, list[Any]]:
    values: dict[str, list[Any]] = {}
    for headers, _metadata, value in form._fields:
        name = headers["name"]
        values.setdefault(name, []).append(value)
    return values


class _AioHTTPResponse:
    def __init__(self, payload: dict[str, Any], status: int = 200) -> None:
        self.payload = payload
        self.status = status

    async def __aenter__(self) -> _AioHTTPResponse:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None

    async def json(self) -> dict[str, Any]:
        return self.payload

    async def text(self) -> str:
        return json.dumps(self.payload)


class _AioHTTPSession:
    closed = False

    def __init__(
        self,
        responses: list[_AioHTTPResponse],
        *,
        get_responses: list[_AioHTTPResponse] | None = None,
    ) -> None:
        self.responses = responses
        self.get_responses = list(get_responses or [])
        self.calls: list[dict[str, Any]] = []
        self.get_calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> _AioHTTPResponse:
        self.calls.append({"url": url, **kwargs})
        return self.responses.pop(0)

    def get(self, url: str, **kwargs: Any) -> _AioHTTPResponse:
        self.get_calls.append({"url": url, **kwargs})
        return self.get_responses.pop(0)


class _HTTPXResponse:
    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        self.payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request("POST", "http://127.0.0.1:8000")
            response = httpx.Response(
                self.status_code,
                request=request,
                text=self.text,
            )
            raise httpx.HTTPStatusError("forced", request=request, response=response)

    def json(self) -> dict[str, Any]:
        return self.payload


class _HTTPXClient:
    is_closed = False

    def __init__(self, payloads: list[dict[str, Any] | _HTTPXResponse]) -> None:
        self.payloads = payloads
        self.calls: list[dict[str, Any]] = []

    async def post(self, url: str, **kwargs: Any) -> _HTTPXResponse:
        self.calls.append({"url": url, **kwargs})
        payload = self.payloads.pop(0)
        if isinstance(payload, _HTTPXResponse):
            return payload
        return _HTTPXResponse(payload)


def test_local_vrag_clients_preserve_legacy_shared_base_when_per_kind_base_implicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAG_EMBED_API_BASE", raising=False)
    monkeypatch.delenv("RAG_RERANK_API_BASE", raising=False)
    monkeypatch.delenv("RAG_OCR_API_BASE", raising=False)
    config = _config(local_vrag_api_base="http://legacy.local:9443/v1")

    assert LocalVisualRAGEmbedder(config).api_base == "http://legacy.local:9443"
    assert LocalVisualRAGReranker(config).api_base == "http://legacy.local:9443"
    assert LocalVisualRAGOCR(config).api_base == "http://legacy.local:9443"


def test_local_vrag_clients_use_explicit_per_kind_bases_before_shared_base() -> None:
    config = _config(
        local_vrag_api_base="http://legacy.local:9443/v1",
        rag_embed_api_base="http://embed.local:9444/v1",
        rag_rerank_api_base="http://rerank.local:9445/v1",
        rag_ocr_api_base="http://ocr.local:9446/v1",
    )

    assert LocalVisualRAGEmbedder(config).api_base == "http://embed.local:9444"
    assert LocalVisualRAGReranker(config).api_base == "http://rerank.local:9445"
    assert LocalVisualRAGOCR(config).api_base == "http://ocr.local:9446"


@pytest.mark.asyncio
async def test_local_vrag_embed_query_sends_json_task_and_configured_model() -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_embed_model=NEMOTRON_EMBED,
        rag_embed_batch_size=1,
        rag_embed_dim_store=2048,
    )
    embedder = LocalVisualRAGEmbedder(config)
    session = _AioHTTPSession(
        [
            _AioHTTPResponse(
                {
                    "model": NEMOTRON_EMBED,
                    "data": [{"index": 0, "embedding": _vector()}],
                }
            )
        ]
    )

    async def get_session() -> _AioHTTPSession:
        return session

    embedder._get_session = get_session  # type: ignore[assignment,method-assign]

    vector = await embedder.embed_query("where is the note?", normalize=False)

    assert session.calls[0]["url"] == "http://127.0.0.1:8000/v1/embeddings"
    assert session.calls[0]["json"] == {
        "model": NEMOTRON_EMBED,
        "input": ["where is the note?"],
        "task": "retrieval.query",
        "encoding_format": "float",
    }
    assert len(vector) == 2048
    assert vector == _vector()


@pytest.mark.asyncio
async def test_local_vrag_embed_batch_json_includes_all_texts_and_document_task() -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_embed_model=NEMOTRON_EMBED,
        rag_embed_batch_size=2,
        rag_embed_dim_store=2048,
    )
    embedder = LocalVisualRAGEmbedder(config)
    session = _AioHTTPSession(
        [
            _AioHTTPResponse(
                {
                    "model": NEMOTRON_EMBED,
                    "data": [
                        {"index": 1, "embedding": _vector(2.0)},
                        {"index": 0, "embedding": _vector(1.0)},
                    ],
                }
            )
        ]
    )

    async def get_session() -> _AioHTTPSession:
        return session

    embedder._get_session = get_session  # type: ignore[assignment,method-assign]

    vectors = await embedder.embed_texts(["alpha", "beta"], normalize=False)

    assert session.calls[0]["url"] == "http://127.0.0.1:8000/v1/embeddings"
    assert session.calls[0]["json"] == {
        "model": NEMOTRON_EMBED,
        "input": ["alpha", "beta"],
        "task": "retrieval.passage",
        "encoding_format": "float",
    }
    assert vectors == [_vector(1.0), _vector(2.0)]


@pytest.mark.asyncio
async def test_local_vrag_embed_artifacts_mode_validates_loaded_revision_after_batch() -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_embed_model=NEMOTRON_EMBED,
        rag_embed_model_revision="582e3bf72aee355e3c59ed89de53543c5b0657ee",
        rag_embed_batch_size=1,
        rag_embed_dim_store=2048,
    )
    object.__setattr__(config, "rag_embedding_index_mode", "artifacts")
    embedder = LocalVisualRAGEmbedder(config)
    session = _AioHTTPSession(
        [
            _AioHTTPResponse(
                {
                    "model": NEMOTRON_EMBED,
                    "data": [{"index": 0, "embedding": _vector()}],
                }
            )
        ],
        get_responses=[
            _AioHTTPResponse(
                {
                    "data": [
                        {
                            "id": "embed_nemotron",
                            "model": NEMOTRON_EMBED,
                            "loaded_revision": "582e3bf72aee355e3c59ed89de53543c5b0657ee",
                        }
                    ]
                }
            )
        ],
    )

    async def get_session() -> _AioHTTPSession:
        return session

    embedder._get_session = get_session  # type: ignore[assignment,method-assign]

    assert await embedder.embed_texts(["alpha"], normalize=False) == [_vector()]
    assert session.get_calls == [{"url": "http://127.0.0.1:8000/v1/models"}]


@pytest.mark.asyncio
async def test_local_vrag_embed_legacy_mode_does_not_read_model_catalog() -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_embed_model=NEMOTRON_EMBED,
        rag_embed_model_revision="expected-but-ignored-outside-artifacts",
        rag_embed_batch_size=1,
        rag_embed_dim_store=2048,
    )
    embedder = LocalVisualRAGEmbedder(config)
    session = _AioHTTPSession(
        [
            _AioHTTPResponse(
                {
                    "model": NEMOTRON_EMBED,
                    "data": [{"index": 0, "embedding": _vector()}],
                }
            )
        ]
    )

    async def get_session() -> _AioHTTPSession:
        return session

    embedder._get_session = get_session  # type: ignore[assignment,method-assign]

    assert await embedder.embed_texts(["alpha"], normalize=False) == [_vector()]
    assert session.get_calls == []


@pytest.mark.asyncio
async def test_local_vrag_embed_artifacts_mode_rejects_revision_mismatch() -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_embed_model=NEMOTRON_EMBED,
        rag_embed_model_revision="expected-revision",
        rag_embed_batch_size=1,
        rag_embed_dim_store=2048,
    )
    object.__setattr__(config, "rag_embedding_index_mode", "artifacts")
    embedder = LocalVisualRAGEmbedder(config)
    session = _AioHTTPSession(
        [
            _AioHTTPResponse(
                {
                    "model": NEMOTRON_EMBED,
                    "data": [{"index": 0, "embedding": _vector()}],
                }
            )
        ],
        get_responses=[
            _AioHTTPResponse(
                {
                    "data": [
                        {
                            "id": "embed_nemotron",
                            "model": NEMOTRON_EMBED,
                            "loaded_revision": "other-revision",
                        }
                    ]
                }
            )
        ],
    )

    async def get_session() -> _AioHTTPSession:
        return session

    embedder._get_session = get_session  # type: ignore[assignment,method-assign]

    with pytest.raises(ValueError, match="revision mismatch.*llama-nemotron-embed-vl-1b-v2"):
        await embedder.embed_texts(["alpha"], normalize=False)


@pytest.mark.asyncio
async def test_local_vrag_embed_artifacts_mode_rejects_missing_loaded_revision() -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_embed_model=NEMOTRON_EMBED,
        rag_embed_model_revision="expected-revision",
        rag_embed_batch_size=1,
        rag_embed_dim_store=2048,
    )
    object.__setattr__(config, "rag_embedding_index_mode", "artifacts")
    embedder = LocalVisualRAGEmbedder(config)
    session = _AioHTTPSession(
        [
            _AioHTTPResponse(
                {
                    "model": NEMOTRON_EMBED,
                    "data": [{"index": 0, "embedding": _vector()}],
                }
            )
        ],
        get_responses=[
            _AioHTTPResponse({"data": [{"id": "embed_nemotron", "model": NEMOTRON_EMBED}]})
        ],
    )

    async def get_session() -> _AioHTTPSession:
        return session

    embedder._get_session = get_session  # type: ignore[assignment,method-assign]

    with pytest.raises(ValueError, match="missing loaded_revision.*llama-nemotron-embed-vl-1b-v2"):
        await embedder.embed_texts(["alpha"], normalize=False)


def test_local_vrag_embed_rejects_required_model_storage_dimension_mismatch() -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_embed_model=NEMOTRON_EMBED,
        rag_embed_dim_store=1024,
    )

    with pytest.raises(ValueError, match="dimension configuration is incompatible"):
        LocalVisualRAGEmbedder(config)


@pytest.mark.asyncio
async def test_local_vrag_legacy_embed_model_respects_configured_storage_dimension() -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_embed_model="legacy-local-embed",
        rag_embed_dim_store=4,
    )
    embedder = LocalVisualRAGEmbedder(config)
    session = _AioHTTPSession(
        [_AioHTTPResponse({"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]}]})]
    )

    async def get_session() -> _AioHTTPSession:
        return session

    embedder._get_session = get_session  # type: ignore[assignment,method-assign]

    assert await embedder.embed_texts(["legacy"], normalize=False) == [[1.0, 0.0, 0.0, 0.0]]


@pytest.mark.asyncio
async def test_local_vrag_embed_batches_default_size_to_ai_local_limit() -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_embed_model="legacy-local-embed",
        rag_embed_dim_store=4,
        rag_embed_batch_size=200,
    )
    embedder = LocalVisualRAGEmbedder(config)
    session = _AioHTTPSession(
        [
            _AioHTTPResponse(
                {
                    "data": [
                        {"index": index, "embedding": [float(index + 1), 0.0, 0.0, 0.0]}
                        for index in range(32)
                    ]
                }
            ),
            _AioHTTPResponse(
                {
                    "data": [
                        {"index": index, "embedding": [float(index + 33), 0.0, 0.0, 0.0]}
                        for index in range(2)
                    ]
                }
            ),
        ]
    )

    async def get_session() -> _AioHTTPSession:
        return session

    embedder._get_session = get_session  # type: ignore[assignment,method-assign]

    vectors = await embedder.embed_texts([f"text-{index}" for index in range(34)], normalize=False)

    assert [len(call["json"]["input"]) for call in session.calls] == [32, 2]
    assert vectors[0] == [1.0, 0.0, 0.0, 0.0]
    assert vectors[-1] == [34.0, 0.0, 0.0, 0.0]


@pytest.mark.asyncio
async def test_local_vrag_embed_image_sends_ai_local_json_data_url() -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_embed_model=NEMOTRON_EMBED,
        rag_embed_dim_store=2048,
    )
    embedder = LocalVisualRAGEmbedder(config)
    image = b"\x89PNG\r\n\x1a\nimage-bytes"
    session = _AioHTTPSession(
        [
            _AioHTTPResponse(
                {
                    "model": NEMOTRON_EMBED,
                    "data": [{"index": 0, "embedding": _vector(3.0)}],
                }
            )
        ]
    )

    async def get_session() -> _AioHTTPSession:
        return session

    embedder._get_session = get_session  # type: ignore[assignment,method-assign]

    vector = await embedder.embed_image(image, text="caption", normalize=False)

    payload = session.calls[0]["json"]
    assert payload["model"] == NEMOTRON_EMBED
    assert payload["task"] == "retrieval.passage"
    assert payload["input"][0]["text"] == "caption"
    assert payload["input"][0]["image"] == (
        "data:image/png;base64," + base64.b64encode(image).decode("ascii")
    )
    assert vector == _vector(3.0)


@pytest.mark.asyncio
async def test_local_vrag_embed_rejects_response_model_mismatch_for_required_model() -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_embed_model=NEMOTRON_EMBED,
        rag_embed_dim_store=2048,
    )
    embedder = LocalVisualRAGEmbedder(config)
    session = _AioHTTPSession(
        [_AioHTTPResponse({"model": "alias", "data": [{"index": 0, "embedding": _vector()}]})]
    )

    async def get_session() -> _AioHTTPSession:
        return session

    embedder._get_session = get_session  # type: ignore[assignment,method-assign]

    with pytest.raises(ValueError, match="response model"):
        await embedder.embed_query("query", normalize=False)


@pytest.mark.asyncio
async def test_local_vrag_embed_rejects_dimension_mismatch_without_truncation() -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_embed_model=NEMOTRON_EMBED,
        rag_embed_dim_store=2048,
    )
    embedder = LocalVisualRAGEmbedder(config)
    session = _AioHTTPSession(
        [
            _AioHTTPResponse(
                {
                    "model": NEMOTRON_EMBED,
                    "data": [{"index": 0, "embedding": _vector(dimensions=1024)}],
                }
            )
        ]
    )

    async def get_session() -> _AioHTTPSession:
        return session

    embedder._get_session = get_session  # type: ignore[assignment,method-assign]

    with pytest.raises(ValueError, match="1024 dimensions; expected 2048"):
        await embedder.embed_query("query", normalize=False)


@pytest.mark.asyncio
async def test_local_vrag_embed_rejects_malformed_indices() -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_embed_model=NEMOTRON_EMBED,
        rag_embed_dim_store=2048,
    )
    embedder = LocalVisualRAGEmbedder(config)
    session = _AioHTTPSession(
        [
            _AioHTTPResponse(
                {
                    "model": NEMOTRON_EMBED,
                    "data": [
                        {"index": 0, "embedding": _vector(1.0)},
                        {"index": 0, "embedding": _vector(2.0)},
                    ],
                }
            )
        ]
    )

    async def get_session() -> _AioHTTPSession:
        return session

    embedder._get_session = get_session  # type: ignore[assignment,method-assign]

    with pytest.raises(ValueError, match="duplicate index"):
        await embedder.embed_texts(["alpha", "beta"], normalize=False)


@pytest.mark.asyncio
async def test_local_vrag_embed_rejects_http_failure_without_zero_fallback() -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_embed_model=NEMOTRON_EMBED,
        rag_embed_dim_store=2048,
    )
    embedder = LocalVisualRAGEmbedder(config)
    session = _AioHTTPSession([_AioHTTPResponse({"detail": "private corpus text"}, status=500)])

    async def get_session() -> _AioHTTPSession:
        return session

    embedder._get_session = get_session  # type: ignore[assignment,method-assign]

    with pytest.raises(RuntimeError) as excinfo:
        await embedder.embed_texts(["query"], normalize=False)
    assert "HTTP 500" in str(excinfo.value)
    assert "private corpus text" not in str(excinfo.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "embedding",
    [[0.0] * 2048, [float("nan"), *([0.0] * 2047)]],
)
async def test_local_vrag_embed_rejects_zero_or_nonfinite_vectors(
    embedding: list[float],
) -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_embed_model=NEMOTRON_EMBED,
        rag_embed_dim_store=2048,
    )
    embedder = LocalVisualRAGEmbedder(config)
    session = _AioHTTPSession(
        [
            _AioHTTPResponse(
                {"model": NEMOTRON_EMBED, "data": [{"index": 0, "embedding": embedding}]}
            )
        ]
    )

    async def get_session() -> _AioHTTPSession:
        return session

    embedder._get_session = get_session  # type: ignore[assignment,method-assign]

    with pytest.raises(ValueError):
        await embedder.embed_query("query", normalize=False)


@pytest.mark.asyncio
async def test_local_vrag_rerank_text_sends_json_and_preserves_negative_scores() -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_rerank_model=NEMOTRON_RERANK,
        local_vrag_rerank_batch_size=2,
    )
    reranker = LocalVisualRAGReranker(config)
    client = _HTTPXClient(
        [
            {
                "model": NEMOTRON_RERANK,
                "results": [
                    {"index": 1, "relevance_score": -0.25},
                    {"index": 0, "relevance_score": 0.75},
                ],
            }
        ]
    )
    reranker._client = client  # type: ignore[assignment]

    scores = await reranker.rerank("query", ["first", "second"])

    assert client.calls[0] == {
        "url": "http://127.0.0.1:8000/v1/rerank",
        "json": {
            "model": NEMOTRON_RERANK,
            "query": "query",
            "documents": ["first", "second"],
        },
    }
    assert scores == [0.75, -0.25]


@pytest.mark.asyncio
async def test_local_vrag_rerank_images_sends_ai_local_json_documents() -> None:
    config = _config(local_vrag_api_base="http://127.0.0.1:8000", rag_rerank_model=NEMOTRON_RERANK)
    reranker = LocalVisualRAGReranker(config)
    image = b"\xff\xd8\xffjpeg-bytes"
    client = _HTTPXClient(
        [
            {
                "model": NEMOTRON_RERANK,
                "results": [
                    {"index": 0, "relevance_score": 0.6},
                    {"index": 1, "relevance_score": 0.4},
                ],
            }
        ]
    )
    reranker._client = client  # type: ignore[assignment]

    scores = await reranker.rerank_with_images("query", [image, b"BMbitmap"], ["a", "b"])

    documents = client.calls[0]["json"]["documents"]
    assert documents[0] == {
        "text": "a",
        "image": "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii"),
    }
    assert documents[1]["text"] == "b"
    assert documents[1]["image"].startswith("data:image/bmp;base64,")
    assert scores == [0.6, 0.4]


@pytest.mark.asyncio
async def test_local_vrag_rerank_mixed_batches_and_preserves_global_order() -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_rerank_model=NEMOTRON_RERANK,
        local_vrag_rerank_batch_size=2,
    )
    reranker = LocalVisualRAGReranker(config)
    client = _HTTPXClient(
        [
            {
                "model": NEMOTRON_RERANK,
                "results": [
                    {"index": 1, "relevance_score": -0.7},
                    {"index": 0, "relevance_score": 0.9},
                ],
            },
            {
                "model": NEMOTRON_RERANK,
                "results": [{"index": 0, "relevance_score": 0.1}],
            },
        ]
    )
    reranker._client = client  # type: ignore[assignment]

    scores = await reranker.rerank_mixed(
        "query",
        [
            {"text": "plain"},
            {"text": "caption", "image": b"\x89PNG\r\n\x1a\nimage"},
            {"text": "tail"},
        ],
    )

    assert [len(call["json"]["documents"]) for call in client.calls] == [2, 1]
    assert client.calls[0]["json"]["documents"][0] == "plain"
    assert client.calls[0]["json"]["documents"][1]["text"] == "caption"
    assert client.calls[0]["json"]["documents"][1]["image"].startswith("data:image/png;base64,")
    assert client.calls[1]["json"]["documents"] == ["tail"]
    assert scores == [0.9, -0.7, 0.1]


@pytest.mark.asyncio
async def test_local_vrag_rerank_images_batches_by_configured_limit() -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_rerank_model=NEMOTRON_RERANK,
        local_vrag_rerank_batch_size=2,
    )
    reranker = LocalVisualRAGReranker(config)
    client = _HTTPXClient(
        [
            {
                "model": NEMOTRON_RERANK,
                "results": [
                    {"index": 1, "relevance_score": 0.2},
                    {"index": 0, "relevance_score": 0.1},
                ],
            },
            {"model": NEMOTRON_RERANK, "results": [{"index": 0, "relevance_score": -0.3}]},
        ]
    )
    reranker._client = client  # type: ignore[assignment]

    scores = await reranker.rerank_with_images("query", [b"BM1", b"BM2", b"BM3"])

    assert [len(call["json"]["documents"]) for call in client.calls] == [2, 1]
    assert scores == [0.1, 0.2, -0.3]


@pytest.mark.asyncio
async def test_local_vrag_rerank_rejects_response_model_mismatch_for_required_model() -> None:
    config = _config(local_vrag_api_base="http://127.0.0.1:8000", rag_rerank_model=NEMOTRON_RERANK)
    reranker = LocalVisualRAGReranker(config)
    client = _HTTPXClient([{"model": "alias", "results": [{"index": 0, "relevance_score": 1.0}]}])
    reranker._client = client  # type: ignore[assignment]

    with pytest.raises(LocalVisualRAGRerankerError, match="response model"):
        await reranker.rerank("query", ["document"])


@pytest.mark.asyncio
async def test_local_vrag_visual_rerank_rejects_missing_scores() -> None:
    config = _config(local_vrag_api_base="http://127.0.0.1:8000", rag_rerank_model=NEMOTRON_RERANK)
    reranker = LocalVisualRAGReranker(config)
    client = _HTTPXClient([{"model": NEMOTRON_RERANK, "results": []}])
    reranker._client = client  # type: ignore[assignment]

    with pytest.raises(LocalVisualRAGRerankerError):
        await reranker.rerank_with_images("query", [b"image"])


@pytest.mark.asyncio
async def test_local_vrag_rerank_reports_rejected_configured_model() -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_rerank_model="legacy-unknown-rerank",
    )
    reranker = LocalVisualRAGReranker(config)
    client = _HTTPXClient([_HTTPXResponse({"detail": "unknown model"}, status_code=400)])
    reranker._client = client  # type: ignore[assignment]

    with pytest.raises(Exception) as excinfo:
        await reranker.rerank("query", ["document"])

    message = str(excinfo.value)
    assert "legacy-unknown-rerank" in message
    assert "HTTP 400" in message
    assert "unknown model" not in message


@pytest.mark.asyncio
async def test_local_vrag_rerank_redacts_private_error_detail(
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_rerank_model="rerank_qwen3_06b",
    )
    reranker = LocalVisualRAGReranker(config)
    private_detail = "Patient Alice diagnosed with condition from uploaded note"
    client = _HTTPXClient(
        [
            _HTTPXResponse({"detail": private_detail}, status_code=500),
            _HTTPXResponse({"detail": private_detail}, status_code=500),
            _HTTPXResponse({"detail": private_detail}, status_code=500),
        ]
    )
    reranker._client = client  # type: ignore[assignment]

    with pytest.raises(Exception) as excinfo:
        await reranker.rerank("query", ["document"])

    message = str(excinfo.value)
    assert "rerank_qwen3_06b" in message
    assert "HTTP 500" in message
    assert private_detail not in message
    assert "Patient Alice" not in message
    assert private_detail not in caplog.text
    assert "Patient Alice" not in caplog.text
    assert len(client.calls) == 3


@pytest.mark.asyncio
async def test_local_vrag_ocr_uses_explicit_ocr_api_base(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(
        local_vrag_api_base="http://legacy.local:8000",
        rag_ocr_api_base="http://ocr.local:8003/v1",
        rag_ocr_model="ocr-profile",
        rag_gundam_tiling_enabled=False,
    )
    ocr = LocalVisualRAGOCR(config)
    calls: list[dict[str, Any]] = []

    class FakeAsyncClient:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
            return None

        async def post(self, url: str, **kwargs: Any) -> _HTTPXResponse:
            calls.append({"url": url, **kwargs})
            return _HTTPXResponse({"text": "recognized text"})

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    await ocr.process_image(b"image", max_tokens=64)

    assert calls[0]["url"] == "http://ocr.local:8003/v1/ocr"
    assert calls[0]["data"] == {"max_new_tokens": "64", "model": "ocr-profile"}


@pytest.mark.asyncio
async def test_local_vrag_ocr_reports_rejected_configured_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_ocr_model="legacy-unknown-ocr",
        rag_gundam_tiling_enabled=False,
    )
    ocr = LocalVisualRAGOCR(config)

    class FakeAsyncClient:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
            return None

        async def post(self, url: str, **kwargs: Any) -> _HTTPXResponse:
            del url, kwargs
            return _HTTPXResponse({"detail": "unknown model"}, status_code=400)

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    result = await ocr.process_image(b"image")

    assert result.error is not None
    assert "legacy-unknown-ocr" in result.error
    assert "HTTP 400" in result.error
    assert "unknown model" not in result.error


@pytest.mark.asyncio
async def test_local_vrag_ocr_redacts_private_error_detail(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_ocr_model="ocr_lighton",
        rag_gundam_tiling_enabled=False,
    )
    ocr = LocalVisualRAGOCR(config)
    private_detail = "Patient Alice diagnosed with condition from uploaded note"

    class FakeAsyncClient:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
            return None

        async def post(self, url: str, **kwargs: Any) -> _HTTPXResponse:
            del url, kwargs
            return _HTTPXResponse({"detail": private_detail}, status_code=500)

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    result = await ocr.process_image(b"image")

    assert result.error is not None
    assert "ocr_lighton" in result.error
    assert "HTTP 500" in result.error
    assert private_detail not in result.error
    assert "Patient Alice" not in result.error
    assert private_detail not in caplog.text
    assert "Patient Alice" not in caplog.text


@pytest.mark.asyncio
async def test_local_vrag_ocr_sends_configured_model(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(
        local_vrag_api_base="http://127.0.0.1:8000",
        rag_ocr_model="ocr_lighton",
        rag_gundam_tiling_enabled=False,
    )
    ocr = LocalVisualRAGOCR(config)
    calls: list[dict[str, Any]] = []

    class FakeAsyncClient:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
            return None

        async def post(self, url: str, **kwargs: Any) -> _HTTPXResponse:
            calls.append({"url": url, **kwargs})
            return _HTTPXResponse({"text": "recognized text"})

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    result = await ocr.process_image(b"image", max_tokens=77)

    assert calls == [
        {
            "url": "http://127.0.0.1:8000/v1/ocr",
            "files": {"file": ("image.png", b"image", "image/png")},
            "data": {"max_new_tokens": "77", "model": "ocr_lighton"},
        }
    ]
    assert result.text == "recognized text"
    assert result.metadata == {"api": "local_vrag", "max_tokens": 77, "model": "ocr_lighton"}
