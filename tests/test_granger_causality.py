from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest


def _load_granger_module() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "graph"
        / "granger_causality.py"
    )
    spec = importlib.util.spec_from_file_location(
        "triple_hybrid_rag.graph.granger_causality_test", module_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


granger = _load_granger_module()
TemporalEdge = cast(Any, granger).TemporalEdge
TemporalSeries = cast(Any, granger).TemporalSeries
GrangerValidationPolicy = cast(Any, granger).GrangerValidationPolicy
GrangerValidationStatus = cast(Any, granger).GrangerValidationStatus
InMemoryGrangerCausalityValidator = cast(Any, granger).InMemoryGrangerCausalityValidator


def _edge(edge_id: str, source: str = "x", target: str = "y") -> Any:
    return TemporalEdge(
        tenant_id="tenant-a",
        topic_id="topic-a",
        edge_id=edge_id,
        source_entity_id=source,
        target_entity_id=target,
        relation_type="causes",
        confidence=0.9,
    )


def _series(entity_id: str, values: tuple[float, ...]) -> Any:
    return TemporalSeries(
        tenant_id="tenant-a",
        topic_id="topic-a",
        entity_id=entity_id,
        values=values,
    )


def test_granger_validator_rejects_null_hypothesis_when_p_value_is_within_threshold() -> None:
    validator = InMemoryGrangerCausalityValidator(tester=lambda _source, _target, _lag: 0.04)

    summary = validator.validate_edges(
        [_edge("edge-1")],
        [
            _series("x", (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)),
            _series("y", (1.0, 1.5, 2.8, 3.7, 5.2, 5.9)),
        ],
        tenant_id="tenant-a",
        topic_id="topic-a",
    )

    assert summary.edge_count == 1
    assert summary.validated_count == 1
    assert summary.unvalidated_count == 0
    assert summary.results[0].status is GrangerValidationStatus.VALIDATED
    assert summary.results[0].validated is True
    assert summary.results[0].pruned is False
    assert summary.results[0].edge.granger_p_value == pytest.approx(0.04)


def test_granger_validator_marks_and_prunes_edges_when_p_value_exceeds_threshold() -> None:
    validator = InMemoryGrangerCausalityValidator(tester=lambda _source, _target, _lag: 0.23)

    result = validator.validate_edges(
        [_edge("edge-1")],
        [
            _series("x", (1.0, 2.0, 1.0, 2.0, 1.0, 2.0)),
            _series("y", (3.0, 3.0, 3.1, 3.0, 3.1, 3.0)),
        ],
        tenant_id="tenant-a",
        topic_id="topic-a",
    ).results[0]

    assert result.status is GrangerValidationStatus.UNVALIDATED
    assert result.validated is False
    assert result.pruned is True
    assert result.p_value == pytest.approx(0.23)
    assert result.to_record()["granger_p_value"] == pytest.approx(0.23)


def test_granger_validator_is_tenant_topic_scoped_and_deterministically_ordered() -> None:
    validator = InMemoryGrangerCausalityValidator(tester=lambda _source, _target, _lag: 0.09)
    edges = [
        _edge("edge-b", source="b", target="target"),
        _edge("edge-a", source="a", target="target"),
        TemporalEdge("tenant-b", "topic-a", "edge-other", "a", "target", "causes"),
    ]
    series = [
        _series("a", (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)),
        _series("b", (2.0, 3.0, 4.0, 5.0, 6.0, 7.0)),
        _series("target", (2.0, 4.0, 6.0, 8.0, 10.0, 12.0)),
    ]

    summary = validator.validate_edges(edges, series, tenant_id="tenant-a", topic_id="topic-a")

    assert [result.edge.edge_id for result in summary.results] == ["edge-a", "edge-b"]
    assert summary.validated_count == 2


def test_granger_validator_returns_unavailable_when_statsmodels_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import_module = granger.importlib.import_module

    def fake_import_module(name: str, package: str | None = None) -> ModuleType:
        if name == "statsmodels.tsa.stattools":
            raise ImportError("statsmodels missing")
        return cast(ModuleType, real_import_module(name, package))

    monkeypatch.setattr(granger.importlib, "import_module", fake_import_module)
    validator = InMemoryGrangerCausalityValidator()

    result = validator.validate_edges(
        [_edge("edge-1")],
        [
            _series("x", (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)),
            _series("y", (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)),
        ],
        tenant_id="tenant-a",
        topic_id="topic-a",
    ).results[0]

    assert result.status is GrangerValidationStatus.UNAVAILABLE
    assert result.validated is False
    assert result.p_value is None
    assert result.reason == "statsmodels is unavailable"


def test_granger_validator_rejects_missing_or_short_series_without_running_tester() -> None:
    calls = 0

    def tester(_source: tuple[float, ...], _target: tuple[float, ...], _lag: int) -> float:
        nonlocal calls
        calls += 1
        return 0.01

    validator = InMemoryGrangerCausalityValidator(tester=tester)
    missing_result = validator.validate_edges(
        [_edge("edge-missing")],
        [_series("x", (1.0, 2.0, 3.0, 4.0, 5.0, 6.0))],
        tenant_id="tenant-a",
        topic_id="topic-a",
    ).results[0]
    short_result = validator.validate_edges(
        [_edge("edge-short")],
        [_series("x", (1.0, 2.0)), _series("y", (1.0, 2.0))],
        tenant_id="tenant-a",
        topic_id="topic-a",
    ).results[0]

    assert missing_result.status is GrangerValidationStatus.INSUFFICIENT_DATA
    assert short_result.status is GrangerValidationStatus.INSUFFICIENT_DATA
    assert calls == 0


class _NoopAsyncContext:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _AcquireConnection:
    def __init__(self, connection: object) -> None:
        self.connection = connection

    async def __aenter__(self) -> object:
        return self.connection

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _SingleConnectionPool:
    def __init__(self, connection: object) -> None:
        self.connection = connection

    def acquire(self) -> _AcquireConnection:
        return _AcquireConnection(self.connection)


def test_granger_p_value_persistence_sql_is_available_but_not_in_beta_schema() -> None:
    schema_sql = (Path(__file__).resolve().parents[1] / "database" / "schema.sql").read_text(
        encoding="utf-8"
    )

    assert "ADD COLUMN IF NOT EXISTS granger_p_value REAL" not in schema_sql
    assert granger.granger_persistence_sql() == (
        "ALTER TABLE rag_relations ADD COLUMN IF NOT EXISTS granger_p_value REAL;"
    )


def test_statsmodels_optional_dependency_is_not_base_dependency() -> None:
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")

    # Beta keeps causal validation dependency-optional at runtime. The
    # missing-provider behavior is covered above, so stabilization must not add
    # statsmodels to the package dependency surface merely to exercise this adapter.
    assert "statsmodels" not in pyproject


@pytest.mark.asyncio
async def test_graph_validate_granger_cli_reports_explicit_insufficient_data_empty_state() -> None:
    from triple_hybrid_rag.cli_graph import graph_validate_granger_payload

    class EmptyConnection:
        def transaction(self) -> Any:
            return _NoopAsyncContext()

        async def execute(self, _query: str, *_args: Any) -> str:
            return "SELECT 1"

        async def fetch(self, _query: str, *_args: Any) -> list[dict[str, Any]]:
            return []

    payload = await graph_validate_granger_payload(
        SimpleNamespace(
            command="graph-validate-granger",
            tenant="tenant-a",
            topic="topic-a",
            limit=100,
            json=True,
        ),
        pool=_SingleConnectionPool(EmptyConnection()),
    )

    assert payload["command"] == "graph-validate-granger"
    assert payload["status"] == "insufficient_data"
    assert payload["tenant_id"] == "tenant-a"
    assert payload["topic_id"] == "topic-a"
    assert payload["edge_count"] == 0
    assert payload["external_services_used"] is False
