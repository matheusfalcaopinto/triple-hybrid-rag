from __future__ import annotations

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.gate_binding import build_eval_gate_binding


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rag_ollama_embed_model", "embedding-variant:new"),
        ("rag_ollama_model", "chat-variant:new"),
        ("jina_embed_model", "jina-embedding-new"),
        ("jina_rerank_model", "jina-reranker-new"),
        ("local_vrag_llm_model", "local-llm-new"),
        ("openai_model", "configured-compatible-new"),
        ("rag_embed_model_revision", "sha256:changed-weights"),
        ("rag_embed_dim_store", 512),
    ],
)
def test_model_binding_changes_for_actual_provider_model_and_revision(
    field: str,
    value: object,
) -> None:
    original = RAGConfig(_env_file=None, rag_config_toml_path="/nonexistent/ignore.toml")
    changed = original.model_copy(update={field: value})
    before = build_eval_gate_binding(config=original, tenant_id="tenant-a", corpus_id="corpus")
    after = build_eval_gate_binding(config=changed, tenant_id="tenant-a", corpus_id="corpus")
    assert before.model_fingerprint != after.model_fingerprint
    assert before.config_fingerprint != after.config_fingerprint
    assert before.corpus_fingerprint == after.corpus_fingerprint
