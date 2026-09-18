from __future__ import annotations

import hashlib
import importlib
import json
import threading
from collections.abc import Iterator, Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from triple_hybrid_rag.contracts import (
    ArtifactKind,
    EvidenceLink,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    SpanOffsets,
)

pytestmark = pytest.mark.integration

Mem0MemoryStore = importlib.import_module("triple_hybrid_rag.memory_mem0").Mem0MemoryStore


class _OpenAICompatibleStub:
    def __init__(self) -> None:
        self.embedding_calls = 0
        self.llm_calls = 0
        self._lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = "Mem0ContractStub/1.0"

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("content-length", "0"))
                body = self.rfile.read(length) if length else b"{}"
                payload = json.loads(body.decode("utf-8"))
                if self.path.endswith("/embeddings"):
                    with owner._lock:
                        owner.embedding_calls += 1
                    inputs = payload.get("input")
                    texts = inputs if isinstance(inputs, list) else [inputs]
                    data = [
                        {
                            "object": "embedding",
                            "index": index,
                            "embedding": _embedding(str(text)),
                        }
                        for index, text in enumerate(texts)
                    ]
                    self._json(
                        {
                            "object": "list",
                            "data": data,
                            "model": payload.get("model") or "stub-embed",
                            "usage": {"prompt_tokens": len(texts), "total_tokens": len(texts)},
                        }
                    )
                    return
                with owner._lock:
                    owner.llm_calls += 1
                self._json(
                    {
                        "id": "chatcmpl-mem0-contract",
                        "object": "chat.completion",
                        "created": 1_776_700_000,
                        "model": payload.get("model") or "stub-chat",
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "{}"},
                            }
                        ],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    }
                )

            def log_message(self, _format: str, *_args: Any) -> None:
                return

            def _json(self, payload: Mapping[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def openai_stub(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Iterator[_OpenAICompatibleStub]:
    if request.config.getoption("--block-network", default=False):
        pytest.skip("real SDK HTTP contract requires loopback networking")
    monkeypatch.setenv("MEM0_TELEMETRY", "false")
    pytest.importorskip("mem0")
    stub = _OpenAICompatibleStub()
    try:
        yield stub
    finally:
        stub.close()


def _embedding(text: str) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [((digest[index] / 255.0) * 2.0) - 1.0 for index in range(8)]


def _sdk_config(root: Path, base_url: str, *, collection_name: str) -> dict[str, Any]:
    return {
        "version": "v1.1",
        "history_db_path": str(root / "history.db"),
        "llm": {
            "provider": "openai",
            "config": {
                "model": "stub-chat",
                "api_key": "synthetic",
                "openai_base_url": base_url,
            },
        },
        "embedder": {
            "provider": "openai",
            "config": {
                "model": "stub-embed",
                "api_key": "synthetic",
                "openai_base_url": base_url,
                "embedding_dims": 8,
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "path": str(root / "qdrant"),
                "collection_name": collection_name,
                "embedding_model_dims": 8,
            },
        },
    }


def _memory(
    memory_id: str,
    tenant_id: str,
    subject_id: str,
    text: str,
    *,
    citation_label: str = "[mem0-contract]",
) -> MemoryRecord:
    now = datetime(2026, 9, 7, 12, 0, 0, tzinfo=UTC)
    evidence = EvidenceLink(
        evidence_id=f"evidence-{tenant_id}-{memory_id}",
        tenant_id=tenant_id,
        owner_type=ArtifactKind.MEMORY,
        owner_id=memory_id,
        document_id=f"doc-{tenant_id}",
        chunk_id=f"chunk-{tenant_id}",
        span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=0, char_end=12),
        weight=1.0,
        extractor_id="mem0-contract-test",
        model_id="stub-model",
        provider="synthetic",
        provider_version="1",
        citation_label=citation_label,
    )
    return MemoryRecord(
        memory_id=memory_id,
        tenant_id=tenant_id,
        subject_id=subject_id,
        scope=MemoryScope.USER,
        text=text,
        fact_key="preference.topic",
        fact_value=text,
        evidence_links=[evidence],
        confidence=0.9,
        created_at=now,
        updated_at=now,
        metadata={"citation_ids": [citation_label], "custom_marker": tenant_id},
    )


def _first(records: list[MemoryRecord], memory_id: str) -> MemoryRecord:
    return next(record for record in records if record.memory_id == memory_id)


def _evidence_label(record: MemoryRecord) -> str:
    evidence = record.evidence_links[0]
    if isinstance(evidence, Mapping):
        return str(evidence["citation_label"])
    return evidence.citation_label


@pytest.mark.asyncio
@pytest.mark.parametrize("embed_provider", ["openai", "ollama"])
async def test_mem0_sdk_contract_preserves_public_ids_and_tenant_scope(
    tmp_path: Path,
    openai_stub: _OpenAICompatibleStub,
    embed_provider: str,
) -> None:
    pytest.importorskip("mem0")
    config = _sdk_config(tmp_path, openai_stub.base_url, collection_name="mem0_contract")
    if embed_provider == "ollama":
        config["embedder"]["provider"] = "ollama"
        config["embedder"]["config"]["ollama_base_url"] = (
            config["embedder"]["config"].pop("openai_base_url").removesuffix("/v1")
        )
    store = Mem0MemoryStore(use_sdk=True, sdk_config=config)

    shared_id = "shared-public-memory"
    tenant_a = await store.put_memory(
        _memory(
            shared_id, "tenant-a", "subject-1", "tenant a likes apples", citation_label="cite-a"
        )
    )
    tenant_b = await store.put_memory(
        _memory(
            shared_id, "tenant-b", "subject-1", "tenant b likes bananas", citation_label="cite-b"
        )
    )
    provider_a = str(tenant_a.metadata["provider_memory_id"])
    provider_b = str(tenant_b.metadata["provider_memory_id"])

    assert tenant_a.memory_id == shared_id
    assert tenant_b.memory_id == shared_id
    assert provider_a and provider_a != shared_id
    assert provider_b and provider_b != shared_id
    assert provider_a != provider_b
    assert openai_stub.embedding_calls >= 2
    assert openai_stub.llm_calls == 0

    assert (await store.health()).ready
    await store.close()
    restarted = Mem0MemoryStore(use_sdk=True, sdk_config=config)
    try:
        raw_sdk = restarted._client()
        with pytest.raises(ValueError, match="Top-level entity parameters"):
            raw_sdk.search("apples", top_k=5, user_id="subject-1")

        tenant_a_export = await restarted.export_memory(
            tenant_id="tenant-a", subject_id="subject-1"
        )
        tenant_b_export = await restarted.export_memory(
            tenant_id="tenant-b", subject_id="subject-1"
        )
        exported_a = _first(tenant_a_export, shared_id)
        exported_b = _first(tenant_b_export, shared_id)

        assert exported_a.text == "tenant a likes apples"
        assert exported_a.created_at == tenant_a.created_at
        assert exported_b.text == "tenant b likes bananas"
        assert exported_a.metadata["provider_memory_id"] == provider_a
        assert exported_b.metadata["provider_memory_id"] == provider_b
        assert exported_a.metadata["citation_ids"] == ["cite-a"]
        assert exported_b.metadata["citation_ids"] == ["cite-b"]
        assert _evidence_label(exported_a) == "cite-a"
        assert _evidence_label(exported_b) == "cite-b"

        search_a = await restarted.search_memory(
            "apples", tenant_id="tenant-a", subject_id="subject-1", top_k=5
        )
        assert [record.memory_id for record in search_a] == [shared_id]
        assert search_a[0].tenant_id == "tenant-a"

        updated_a = await restarted.update_memory(
            tenant_id="tenant-a",
            subject_id="subject-1",
            memory_id=shared_id,
            updates={
                "text": "tenant a likes pears",
                "metadata": {"tenant_id": "tenant-b", "custom_marker": "attempted-confused-scope"},
            },
        )
        assert updated_a is not None
        assert updated_a.tenant_id == "tenant-a"
        assert updated_a.memory_id == shared_id
        assert updated_a.metadata["provider_memory_id"] == provider_a

        after_update_b = await restarted.export_memory(tenant_id="tenant-b", subject_id="subject-1")
        assert _first(after_update_b, shared_id).text == "tenant b likes bananas"
        assert _first(after_update_b, shared_id).metadata["provider_memory_id"] == provider_b

        bulk_records = [
            _memory(
                f"bulk-{index:02d}",
                "tenant-export",
                "subject-export",
                f"bulk memory {index:02d}",
            )
            for index in range(25)
        ]
        for record in bulk_records:
            await restarted.put_memory(record)
        exported_bulk = await restarted.export_memory(
            tenant_id="tenant-export", subject_id="subject-export"
        )
        assert {record.memory_id for record in exported_bulk} == {
            f"bulk-{index:02d}" for index in range(25)
        }

        expiry = datetime.now(UTC) + timedelta(days=1)
        await restarted.put_memory(
            replace(_memory("expiring", "tenant-a", "subject-1", "auditable"), expires_at=expiry)
        )
        assert (
            await restarted.apply_retention(
                tenant_id="tenant-a", subject_id="subject-1", now=expiry + timedelta(seconds=1)
            )
            == 1
        )
        retained = await restarted.export_memory(
            tenant_id="tenant-a", subject_id="subject-1", include_deleted=True
        )
        assert _first(retained, "expiring").status == MemoryStatus.EXPIRED
        assert _evidence_label(_first(retained, "expiring")) == "[mem0-contract]"
        assert (
            await restarted.apply_retention(
                tenant_id="tenant-a", subject_id="subject-1", now=expiry + timedelta(seconds=2)
            )
            == 0
        )

        deleted = await restarted.delete_memory(
            tenant_id="tenant-a", subject_id="subject-1", memory_ids=[shared_id]
        )
        assert deleted == 1
        assert await restarted.export_memory(tenant_id="tenant-a", subject_id="subject-1") == []
        remaining_b = await restarted.export_memory(tenant_id="tenant-b", subject_id="subject-1")
        assert [_first(remaining_b, shared_id).text] == ["tenant b likes bananas"]
        assert openai_stub.llm_calls == 0
    finally:
        await restarted.close()
