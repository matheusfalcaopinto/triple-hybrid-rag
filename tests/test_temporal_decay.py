from __future__ import annotations

import importlib.util
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, cast
from uuid import uuid4

import pytest

from triple_hybrid_rag.config import RAGConfig

NOW = datetime(2026, 5, 15, 12, 0, 0)


def _load_temporal_decay_module() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "graph"
        / "temporal_decay.py"
    )
    spec = importlib.util.spec_from_file_location(
        "triple_hybrid_rag.graph.temporal_decay", module_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


temporal_decay = _load_temporal_decay_module()
DecayFunction = cast(Any, temporal_decay).DecayFunction
InformationType = cast(Any, temporal_decay).InformationType
TemporalDecayPolicy = cast(Any, temporal_decay).TemporalDecayPolicy
apply_temporal_decay = cast(Any, temporal_decay).apply_temporal_decay
apply_temporal_decay_to_fact = cast(Any, temporal_decay).apply_temporal_decay_to_fact
half_life_for_information_type = cast(Any, temporal_decay).half_life_for_information_type
temporal_decay_factor = cast(Any, temporal_decay).temporal_decay_factor


def test_half_lives_match_information_type_contract() -> None:
    assert half_life_for_information_type("breaking_news") == timedelta(hours=5)
    assert half_life_for_information_type("market_data") == timedelta(hours=24)
    assert half_life_for_information_type("policy") == timedelta(days=7)
    assert half_life_for_information_type("structural") == timedelta(days=365)


def test_decay_factor_uses_exact_exponential_half_life() -> None:
    assert temporal_decay_factor(
        information_type=InformationType.BREAKING_NEWS,
        fact_timestamp=NOW - timedelta(hours=5),
        reference_timestamp=NOW,
        decay_function=DecayFunction.EXPONENTIAL,
    ) == pytest.approx(0.5)
    assert temporal_decay_factor(
        information_type="market_data",
        fact_timestamp=NOW - timedelta(hours=48),
        reference_timestamp=NOW,
    ) == pytest.approx(0.25)


def test_breaking_news_decays_faster_than_longer_lived_information() -> None:
    fact_timestamp = NOW - timedelta(days=1)

    breaking_news = temporal_decay_factor(
        information_type="breaking_news",
        fact_timestamp=fact_timestamp,
        reference_timestamp=NOW,
    )
    market_data = temporal_decay_factor(
        information_type="market_data",
        fact_timestamp=fact_timestamp,
        reference_timestamp=NOW,
    )
    policy = temporal_decay_factor(
        information_type="policy",
        fact_timestamp=fact_timestamp,
        reference_timestamp=NOW,
    )
    structural = temporal_decay_factor(
        information_type="structural",
        fact_timestamp=fact_timestamp,
        reference_timestamp=NOW,
    )

    assert breaking_news < market_data < policy < structural


def test_apply_temporal_decay_scales_fact_confidence_for_retrieval_or_voting_callers() -> None:
    decayed = apply_temporal_decay(
        confidence=0.8,
        information_type="policy",
        fact_timestamp=NOW - timedelta(days=7),
        reference_timestamp=NOW,
    )

    assert decayed == pytest.approx(0.4)


def test_disabled_policy_from_default_config_leaves_confidence_unchanged() -> None:
    config = RAGConfig(_env_file=None)
    policy = TemporalDecayPolicy.from_config(config)

    assert config.rag_temporal_decay_enabled is False
    assert policy.enabled is False
    assert policy.decayed_confidence(
        confidence=0.8,
        information_type="breaking_news",
        fact_timestamp=NOW - timedelta(days=30),
        reference_timestamp=NOW,
    ) == pytest.approx(0.8)


def test_enabled_config_policy_applies_decay() -> None:
    config = RAGConfig(_env_file=None, rag_temporal_decay_enabled=True)
    policy = TemporalDecayPolicy.from_config(config)

    assert policy.decayed_confidence(
        confidence=0.8,
        information_type="market_data",
        fact_timestamp=NOW - timedelta(hours=24),
        reference_timestamp=NOW,
    ) == pytest.approx(0.4)


def test_api_disabled_argument_leaves_valid_confidence_unchanged() -> None:
    assert apply_temporal_decay(
        confidence=0.7,
        information_type="breaking_news",
        fact_timestamp=NOW - timedelta(days=365),
        reference_timestamp=NOW,
        enabled=False,
    ) == pytest.approx(0.7)


def test_fact_like_bitemporal_object_can_supply_timestamp_and_confidence() -> None:
    class FactLike:
        confidence = 0.9
        t_valid = NOW - timedelta(days=365)

    assert apply_temporal_decay_to_fact(
        FactLike(),
        information_type="structural",
        reference_timestamp=NOW,
    ) == pytest.approx(0.45)


def test_validation_rejects_invalid_inputs_deterministically() -> None:
    with pytest.raises(ValueError, match="confidence"):
        apply_temporal_decay(
            confidence=1.1,
            information_type="policy",
            fact_timestamp=NOW,
            reference_timestamp=NOW,
        )
    with pytest.raises(ValueError, match="unsupported information_type"):
        temporal_decay_factor(
            information_type="rumor",
            fact_timestamp=NOW,
            reference_timestamp=NOW,
        )
    with pytest.raises(ValueError, match="fact_timestamp"):
        temporal_decay_factor(
            information_type="market_data",
            fact_timestamp=NOW + timedelta(seconds=1),
            reference_timestamp=NOW,
        )


def test_temporal_decay_module_requires_no_external_infrastructure() -> None:
    external_modules_before = {
        name for name in ("asyncpg", "redis", "openai") if name in sys.modules
    }
    loaded_module = _load_temporal_decay_module()
    external_modules_after = {
        name for name in ("asyncpg", "redis", "openai") if name in sys.modules
    }

    assert loaded_module.__name__ == "triple_hybrid_rag.graph.temporal_decay"
    assert external_modules_after == external_modules_before


def test_voting_integration_leaves_scores_unchanged_when_temporal_decay_is_disabled() -> None:
    voting = _voting_components()
    protocol = voting.BlindVotingProtocol(
        voting.BlindVotingConfig(
            source_weights={"source-a": 1.0},
            evidence_half_life=timedelta(days=365),
            temporal_decay_policy=TemporalDecayPolicy(enabled=False),
        )
    )
    protocol.cast_vote(_ballot("source-a", voting.VoteChoice.SUPPORT, submitted_at=NOW))

    result = protocol.tally_fact(
        tenant_id="tenant-a",
        fact_id="fact-temporal",
        fact_type="breaking_news",
        tally_timestamp=NOW,
        information_type="breaking_news",
        fact_timestamp=NOW - timedelta(hours=5),
    )

    assert result.support_score == pytest.approx(1.0)
    assert result.metadata["fact_temporal_decay"]["enabled"] is False


def test_voting_integration_applies_information_type_decay_with_explicit_reference_time() -> None:
    voting = _voting_components()
    config = RAGConfig(_env_file=None, rag_temporal_decay_enabled=True)
    protocol = voting.BlindVotingProtocol(
        voting.BlindVotingConfig(
            source_weights={"source-a": 1.0},
            evidence_half_life=timedelta(days=365),
            temporal_decay_policy=TemporalDecayPolicy.from_config(config),
        )
    )
    protocol.cast_vote(_ballot("source-a", voting.VoteChoice.SUPPORT, submitted_at=NOW))

    result = protocol.tally_fact(
        tenant_id="tenant-a",
        fact_id="fact-temporal",
        fact_type="market_data",
        tally_timestamp=NOW,
        information_type="market_data",
        fact_timestamp=NOW - timedelta(hours=24),
    )

    assert result.support_score == pytest.approx(0.5)
    assert result.metadata["fact_temporal_decay"] == {
        "enabled": True,
        "information_type": "market_data",
        "fact_timestamp": (NOW - timedelta(hours=24)).isoformat(),
        "reference_timestamp": NOW.isoformat(),
    }


def test_voting_integration_infers_information_type_and_timestamp_from_ballot_metadata() -> None:
    voting = _voting_components()
    protocol = voting.BlindVotingProtocol(
        voting.BlindVotingConfig(
            source_weights={"source-a": 1.0},
            evidence_half_life=timedelta(days=365),
            temporal_decay_policy=TemporalDecayPolicy(enabled=True),
        )
    )
    protocol.cast_vote(
        _ballot(
            "source-a",
            voting.VoteChoice.SUPPORT,
            submitted_at=NOW,
            metadata={"information_type": "policy", "t_valid": NOW - timedelta(days=7)},
        )
    )

    result = protocol.tally_fact(
        tenant_id="tenant-a",
        fact_id="fact-temporal",
        fact_type="regulation",
        tally_timestamp=NOW,
    )

    assert result.support_score == pytest.approx(0.5)
    assert result.metadata["fact_temporal_decay"]["information_type"] == "policy"


def test_sql_graph_retrieval_applies_temporal_decay_when_enabled_and_metadata_present() -> None:
    sql_fallback = _sql_fallback_components()
    policy = TemporalDecayPolicy(enabled=True)

    results = sql_fallback._rows_to_search_results(
        [
            _graph_row(
                metadata={"information_type": "market_data", "t_valid": NOW - timedelta(hours=24)}
            )
        ],
        ["market"],
        temporal_decay_policy=policy,
        temporal_decay_reference_timestamp=NOW,
    )

    assert results[0].graph_score == pytest.approx(0.5)
    assert results[0].metadata["temporal_decay"] == {
        "enabled": True,
        "information_type": "market_data",
        "fact_timestamp": (NOW - timedelta(hours=24)).isoformat(),
        "reference_timestamp": NOW.isoformat(),
        "original_graph_score": 1.0,
        "decayed_graph_score": 0.5,
    }


def test_sql_graph_retrieval_leaves_score_unchanged_when_decay_disabled() -> None:
    sql_fallback = _sql_fallback_components()
    policy = TemporalDecayPolicy(enabled=False)

    results = sql_fallback._rows_to_search_results(
        [
            _graph_row(
                metadata={"information_type": "breaking_news", "t_valid": NOW - timedelta(hours=5)}
            )
        ],
        ["news"],
        temporal_decay_policy=policy,
        temporal_decay_reference_timestamp=NOW,
    )

    assert results[0].graph_score == pytest.approx(1.0)
    assert "temporal_decay" not in results[0].metadata


def test_sql_graph_retrieval_leaves_score_unchanged_when_timestamp_metadata_absent() -> None:
    sql_fallback = _sql_fallback_components()
    policy = TemporalDecayPolicy(enabled=True)

    results = sql_fallback._rows_to_search_results(
        [_graph_row(metadata={"information_type": "policy"})],
        ["policy"],
        temporal_decay_policy=policy,
        temporal_decay_reference_timestamp=NOW,
    )

    assert results[0].graph_score == pytest.approx(1.0)
    assert "temporal_decay" not in results[0].metadata


@pytest.mark.asyncio
async def test_retrieval_service_db_graph_fallback_wires_configured_temporal_decay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retrieval_service = _retrieval_service_components()
    config = RAGConfig(
        _env_file=None,
        rag_temporal_decay_enabled=True,
        rag_graph_top_k=5,
    )
    service = retrieval_service.CanonicalRetrievalService(config=config, pool=_fake_graph_pool())
    monkeypatch.setattr(
        service,
        "_temporal_decay_reference_timestamp",
        lambda _policy: NOW,
    )

    results = await service._graph_candidates(
        retrieval_service.QueryPlan(keywords=["market"], graph_top_k=1),
        "market update",
        "tenant-a",
    )

    assert results[0].graph_score == pytest.approx(0.5)
    assert results[0].metadata["temporal_decay"]["information_type"] == "market_data"


@pytest.mark.asyncio
async def test_retrieval_service_injected_graph_search_path_is_not_temporally_decayed() -> None:
    retrieval_service = _retrieval_service_components()
    result = retrieval_service.SearchResult(source_channel=retrieval_service.SearchChannel.GRAPH)
    result.graph_score = 1.0
    result.metadata.update(
        {"information_type": "market_data", "t_valid": NOW - timedelta(hours=24)}
    )

    async def graph_search(_query: str, top_k: int) -> list[Any]:
        return [result]

    service = retrieval_service.CanonicalRetrievalService(
        config=RAGConfig(_env_file=None, rag_temporal_decay_enabled=True),
        graph_search_fn=graph_search,
    )

    results = await service._graph_candidates(
        retrieval_service.QueryPlan(keywords=["market"], graph_top_k=1),
        "market update",
        "tenant-a",
    )

    assert results[0].graph_score == pytest.approx(1.0)
    assert "temporal_decay" not in results[0].metadata


def _voting_components() -> Any:
    from triple_hybrid_rag.graph import voting

    return voting


def _sql_fallback_components() -> Any:
    from triple_hybrid_rag.graph import sql_fallback

    return sql_fallback


def _retrieval_service_components() -> Any:
    _install_optional_dependency_stubs()
    from triple_hybrid_rag.retrieval import service

    return service


def _install_optional_dependency_stubs() -> None:
    if "openai" not in sys.modules:
        openai_stub = ModuleType("openai")
        cast(Any, openai_stub).OpenAI = object
        cast(Any, openai_stub).AsyncOpenAI = object
        cast(Any, openai_stub).APIStatusError = RuntimeError
        sys.modules["openai"] = openai_stub
    if "tenacity" not in sys.modules:
        tenacity_stub = ModuleType("tenacity")
        tenacity_stub_any = cast(Any, tenacity_stub)
        tenacity_stub_any.AsyncRetrying = object
        tenacity_stub_any.retry = lambda *_args, **_kwargs: (lambda fn: fn)
        tenacity_stub_any.retry_if_exception_type = lambda *_args, **_kwargs: None
        tenacity_stub_any.stop_after_attempt = lambda *_args, **_kwargs: None
        tenacity_stub_any.wait_exponential = lambda *_args, **_kwargs: None
        sys.modules["tenacity"] = tenacity_stub


def _ballot(
    source_id: str,
    choice: Any,
    *,
    submitted_at: datetime,
    metadata: dict[str, object] | None = None,
) -> Any:
    return _voting_components().BlindVoteBallot(
        tenant_id="tenant-a",
        fact_id="fact-temporal",
        fact_type="breaking_news",
        source_id=source_id,
        choice=choice,
        submitted_at=submitted_at,
        metadata=metadata or {},
    )


def _graph_row(*, metadata: dict[str, object]) -> dict[str, object]:
    return {
        "child_id": uuid4(),
        "parent_id": uuid4(),
        "document_id": uuid4(),
        "text": "Graph fact chunk",
        "page": 1,
        "modality": "text",
        "match_count": 1,
        "metadata": metadata,
    }


class _FakeGraphConn:
    async def fetch(self, query: str, *_args: object) -> list[dict[str, object]]:
        if "SELECT d.id AS document_id FROM rag_documents d" in query:
            return [{"document_id": identifier} for identifier in cast(list[object], _args[2])]
        if "FROM rag_entities" in query:
            return [{"id": uuid4()}]
        if "FROM rag_relations" in query:
            return []
        if "FROM rag_entity_mentions" in query:
            return [
                _graph_row(
                    metadata={
                        "information_type": "market_data",
                        "t_valid": NOW - timedelta(hours=24),
                    }
                )
            ]
        return []


class _FakeGraphPool:
    def acquire(self) -> Any:
        return _FakeGraphAcquire()


class _FakeGraphAcquire:
    async def __aenter__(self) -> _FakeGraphConn:
        return _FakeGraphConn()

    async def __aexit__(self, *_exc_info: object) -> None:
        return None


def _fake_graph_pool() -> Any:
    return _FakeGraphPool()
