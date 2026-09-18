import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.reranker import Reranker, _parse_rerank_scores, get_reranker


def test_parse_rerank_scores_results_format():
    payload = {
        "results": [
            {"index": 0, "relevance_score": 0.9},
            {"index": 1, "relevance_score": 0.1},
        ]
    }

    scores = _parse_rerank_scores(payload, expected_len=2)
    assert scores == [0.9, 0.1]


def test_parse_rerank_scores_data_format():
    payload = {"data": [{"score": 0.3}, {"score": 0.6}]}
    scores = _parse_rerank_scores(payload, expected_len=2)
    assert scores == [0.3, 0.6]


@pytest.mark.parametrize("provider", ["mystery", "ollama", "openai-compatible", ""])
def test_unknown_reranker_does_not_select_a_default_endpoint(provider):
    with pytest.raises(ValueError, match="Unsupported reranker provider"):
        get_reranker(RAGConfig(_env_file=None, rag_rerank_provider=provider))


def test_legacy_local_reranker_remains_explicitly_supported():
    config = RAGConfig(_env_file=None, rag_rerank_provider="local")
    assert isinstance(get_reranker(config), Reranker)
