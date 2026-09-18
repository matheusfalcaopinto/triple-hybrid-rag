"""Public backend mounting and server authorization of answer filing."""

import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from triple_hybrid_rag.api.memory import AuthorizedMemoryContext
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.ingestion.answer_to_corpus import AnswerToCorpus


def _load_dashboard_main() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "answer_filing_contract_helpers", Path(__file__).with_name("test_api_contracts.py")
    )
    assert spec is not None and spec.loader is not None
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    return cast(ModuleType, helpers._load_dashboard_main())


@pytest.mark.parametrize("role,expected", [("member", 201), ("viewer", 403)])
def test_answer_filing_mount_uses_server_subject_and_write_role(
    monkeypatch: pytest.MonkeyPatch, role: str, expected: int
) -> None:
    main = _load_dashboard_main()
    captured: dict[str, Any] = {}

    async def authorize(request: Any) -> AuthorizedMemoryContext:
        request.state.auth_user = SimpleNamespace(roles=[role])
        return AuthorizedMemoryContext(
            config=cast(Any, RAGConfig)(
                _env_file=None, rag_config_toml_path="", rag_answer_corpus_enabled=True
            ),
            tenant_id="tenant-a",
            subject_id="server-user",
            pool=object(),
        )

    async def ingest(self: Any, *args: Any, **kwargs: Any) -> str:
        captured.update(kwargs)
        assert self.tenant_id == "tenant-a" and self.subject_id == "server-user"
        return "filed-answer"

    async def load(self: Any, **kwargs: Any) -> list[Any]:
        return []

    monkeypatch.setattr(main, "_authorize_memory_request", authorize)
    monkeypatch.setattr(AnswerToCorpus, "ingest_answer", ingest)
    monkeypatch.setattr(AnswerToCorpus, "load_durable_entries", load)
    response = TestClient(main.app).post(
        "/v1/answer-corpus",
        headers={"X-Tenant-ID": "evil", "X-Subject-ID": "evil", "X-Subject-Roles": "owner"},
        json={"answer_text": "A sourced answer", "confidence": 0.9, "sources": ["doc-a"]},
    )
    assert response.status_code == expected, response.text
    if expected == 201:
        assert captured["tenant_id"] == "tenant-a"
        assert captured["subject_id"] == "server-user"
        assert response.json()["entry_id"] == "filed-answer"
    else:
        assert captured == {}


def test_answer_filing_mount_propagates_missing_authentication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main = _load_dashboard_main()

    async def authorize(request: Any) -> AuthorizedMemoryContext:
        raise HTTPException(status_code=401, detail="Not authenticated")

    monkeypatch.setattr(main, "_authorize_memory_request", authorize)
    client = TestClient(main.app)
    assert client.get("/v1/answer-corpus/export").status_code == 401
    assert "/v1/answer-corpus" in client.get("/openapi.json").json()["paths"]
