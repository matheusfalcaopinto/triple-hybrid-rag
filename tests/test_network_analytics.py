from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

from triple_hybrid_rag.analytics.network_analytics import (
    DynamicCentralityManager,
    GraphEventType,
    NetworkGraph,
    SIRSimulationConfig,
    compute_centrality,
    run_network_analytics,
    simulate_sir,
)


class _FakeEncoding:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


class _FakeOpenAIStatusError(Exception):
    pass


class _FakeAsyncOpenAI:
    def __init__(self, *args: object, **kwargs: object) -> None:
        self.args = args
        self.kwargs = kwargs


class _FakeAsyncRetrying:
    def __init__(self, *args: object, **kwargs: object) -> None:
        self.args = args
        self.kwargs = kwargs

    def __aiter__(self) -> _FakeAsyncRetrying:
        return self

    async def __anext__(self) -> object:
        raise StopAsyncIteration


def _fake_retry(*args: object, **kwargs: object) -> Any:
    if args and callable(args[0]) and len(args) == 1 and not kwargs:
        return args[0]

    def decorator(func: Any) -> Any:
        return func

    return decorator


def _fake_retry_option(*_args: object, **_kwargs: object) -> object:
    return object()


def _fake_parse_options_header(
    value: bytes | str,
) -> tuple[bytes | str, dict[bytes | str, bytes | str]]:
    return value, {}


def _install_optional_dependency_stubs() -> None:
    if "tiktoken" not in sys.modules:
        fake_tiktoken = ModuleType("tiktoken")
        fake_tiktoken_any = cast(Any, fake_tiktoken)
        fake_tiktoken_any.encoding_for_model = lambda _model: _FakeEncoding()
        fake_tiktoken_any.get_encoding = lambda _encoding: _FakeEncoding()
        sys.modules["tiktoken"] = fake_tiktoken

    fake_python_multipart = sys.modules.get("python_multipart") or ModuleType("python_multipart")
    fake_python_multipart_any = cast(Any, fake_python_multipart)
    fake_python_multipart_any.__version__ = "0.0.13"
    fake_python_multipart_any.__all__ = ["__version__"]
    fake_python_multipart_any.__path__ = []

    fake_multipart_submodule = ModuleType("python_multipart.multipart")
    cast(Any, fake_multipart_submodule).parse_options_header = _fake_parse_options_header
    fake_python_multipart_any.multipart = fake_multipart_submodule
    sys.modules["python_multipart"] = fake_python_multipart
    sys.modules["python_multipart.multipart"] = fake_multipart_submodule

    if "openai" not in sys.modules:
        fake_openai = ModuleType("openai")
        fake_openai_any = cast(Any, fake_openai)
        fake_openai_any.APIStatusError = _FakeOpenAIStatusError
        fake_openai_any.AsyncOpenAI = _FakeAsyncOpenAI
        sys.modules["openai"] = fake_openai

    if "tenacity" not in sys.modules:
        fake_tenacity = ModuleType("tenacity")
        fake_tenacity_any = cast(Any, fake_tenacity)
        fake_tenacity_any.AsyncRetrying = _FakeAsyncRetrying
        fake_tenacity_any.retry = _fake_retry
        fake_tenacity_any.retry_if_exception_type = _fake_retry_option
        fake_tenacity_any.stop_after_attempt = _fake_retry_option
        fake_tenacity_any.wait_exponential = _fake_retry_option
        sys.modules["tenacity"] = fake_tenacity


def _load_dashboard_main() -> ModuleType:
    _install_optional_dependency_stubs()
    module_path = Path(__file__).resolve().parents[1] / "dashboard" / "backend" / "main.py"
    spec = importlib.util.spec_from_file_location("dashboard_network_under_test", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _path_graph() -> NetworkGraph:
    return NetworkGraph(
        nodes=("A", "B", "C", "D"),
        edges=(("A", "B"), ("B", "C"), ("C", "D")),
        directed=False,
    )


def test_pagerank_is_normalized_and_covers_all_nodes() -> None:
    graph = NetworkGraph(
        nodes=("A", "B", "C"),
        edges=(("A", "B"), ("B", "C"), ("C", "A")),
        directed=True,
    )

    centrality = compute_centrality(graph)

    assert set(centrality.pagerank) == {"A", "B", "C"}
    assert sum(centrality.pagerank.values()) == pytest.approx(1.0)
    assert set(centrality.betweenness) == {"A", "B", "C"}
    assert set(centrality.eigenvector) == {"A", "B", "C"}


def test_path_graph_betweenness_ranks_middle_nodes_highest() -> None:
    centrality = compute_centrality(_path_graph())

    ranked = sorted(
        centrality.betweenness,
        key=lambda node: centrality.betweenness[node],
        reverse=True,
    )

    assert ranked[:2] == ["B", "C"]
    assert centrality.betweenness["B"] == pytest.approx(centrality.betweenness["C"])
    assert centrality.betweenness["B"] > centrality.betweenness["A"]
    assert centrality.betweenness["C"] > centrality.betweenness["D"]


def test_sir_converges_deterministically() -> None:
    first = simulate_sir(
        _path_graph(),
        SIRSimulationConfig(
            infection_probability=1.0,
            recovery_probability=1.0,
            initial_infected_count=1,
            max_steps=10,
            seed=3,
        ),
    )
    second = simulate_sir(
        _path_graph(),
        SIRSimulationConfig(
            infection_probability=1.0,
            recovery_probability=1.0,
            initial_infected_count=1,
            max_steps=10,
            seed=3,
        ),
    )

    assert first.converged is True
    assert first.trajectory == second.trajectory
    assert first.infected_nodes == ()
    assert first.trajectory[-1]["recovered"] >= 1


def test_network_analytics_rejects_invalid_graph_edges() -> None:
    with pytest.raises(ValueError, match="unknown node"):
        NetworkGraph(nodes=("A", "B"), edges=(("A", "C"),))


def test_network_analytics_record_is_serializable() -> None:
    result = run_network_analytics(
        _path_graph(),
        SIRSimulationConfig(infection_probability=1.0, recovery_probability=1.0, seed=5),
    )
    record = result.to_record()

    assert record["centrality"]["node_count"] == 4
    assert record["centrality"]["external_services_used"] is False
    assert record["sir"]["converged"] is True
    assert record["external_services_used"] is False


def test_dashboard_centrality_endpoint_returns_v1_json_shape() -> None:
    main = _load_dashboard_main()
    request = main.NetworkCentralityRequest(
        nodes=["A", "B", "C", "D"],
        edges=[
            main.NetworkEdgeRequest(source="A", target="B"),
            main.NetworkEdgeRequest(source="B", target="C"),
            main.NetworkEdgeRequest(source="C", target="D"),
        ],
        directed=False,
        infection_probability=1.0,
        recovery_probability=1.0,
        seed=7,
    )

    payload = asyncio.run(main.v1_network_centrality(request))
    network = payload["network"]
    centrality = network["centrality"]
    sir = network["sir"]

    assert payload["api_version"] == "v1"
    assert centrality["node_count"] == 4
    assert set(centrality["pagerank"]) == {"A", "B", "C", "D"}
    assert sum(centrality["pagerank"].values()) == pytest.approx(1.0)
    assert sir["model"] == "sir"
    assert sir["converged"] is True
    assert network["external_services_used"] is False


class _FakeClock:
    """Controllable monotonic clock for deterministic debounce tests."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = start

    def advance(self, seconds: float) -> None:
        self._now += seconds

    def __call__(self) -> float:
        return self._now


def _triangle_graph() -> NetworkGraph:
    return NetworkGraph(
        nodes=("X", "Y", "Z"),
        edges=(("X", "Y"), ("Y", "Z"), ("Z", "X")),
        directed=False,
    )


def _square_graph() -> NetworkGraph:
    return NetworkGraph(
        nodes=("A", "B", "C", "D"),
        edges=(("A", "B"), ("B", "C"), ("C", "D"), ("D", "A")),
        directed=False,
    )


@pytest.mark.test_recompute_after_event
def test_dynamic_centrality_recomputes_after_fact_promotion_event() -> None:
    clock = _FakeClock(0.0)
    manager = DynamicCentralityManager(debounce_seconds=300.0, clock=clock)

    manager.recompute(_triangle_graph())
    assert manager.cached_centrality is not None
    assert set(manager.cached_centrality.pagerank) == {"X", "Y", "Z"}
    initial_pr = dict(manager.cached_centrality.pagerank)

    clock.advance(301.0)

    result = manager.handle_event(_square_graph(), GraphEventType.FACT_PROMOTION)
    assert result is not None
    assert manager.cached_centrality is not None
    assert set(manager.cached_centrality.pagerank) == {"A", "B", "C", "D"}

    new_pr = dict(manager.cached_centrality.pagerank)
    assert new_pr != initial_pr


@pytest.mark.test_recompute_after_event
def test_dynamic_centrality_debounce_prevents_recomputation_within_window() -> None:
    clock = _FakeClock(0.0)
    manager = DynamicCentralityManager(debounce_seconds=300.0, clock=clock)

    manager.recompute(_triangle_graph())
    assert manager.cached_centrality is not None
    pr_after_first = dict(manager.cached_centrality.pagerank)

    clock.advance(10.0)  # Only 10 seconds passed — inside debounce window

    result = manager.handle_event(_square_graph(), GraphEventType.EDGE_ADDITION)
    assert result is None
    assert manager.cached_centrality is not None
    pr_after_debounced = dict(manager.cached_centrality.pagerank)

    assert pr_after_debounced == pr_after_first
    assert len(manager.pending_events) == 1
    assert manager.pending_events[0] == GraphEventType.EDGE_ADDITION


@pytest.mark.test_recompute_after_event
def test_dynamic_centrality_recomputes_after_debounce_window_expires() -> None:
    clock = _FakeClock(0.0)
    manager = DynamicCentralityManager(debounce_seconds=300.0, clock=clock)

    manager.recompute(_triangle_graph())
    pr_initial = dict(manager.cached_centrality.pagerank)

    clock.advance(300.0)  # Exactly at the debounce boundary

    result = manager.handle_event(_square_graph(), GraphEventType.EDGE_REMOVAL)
    assert result is not None
    pr_after = dict(manager.cached_centrality.pagerank)
    assert pr_after != pr_initial
    assert len(manager.pending_events) == 0


@pytest.mark.test_recompute_after_event
def test_dynamic_centrality_edge_addition_event_triggers_recomputation() -> None:
    clock = _FakeClock(0.0)
    manager = DynamicCentralityManager(debounce_seconds=300.0, clock=clock)

    manager.recompute(_triangle_graph())
    initial_betweenness = dict(manager.cached_centrality.betweenness)
    initial_eigenvector = dict(manager.cached_centrality.eigenvector)
    initial_pagerank = dict(manager.cached_centrality.pagerank)

    clock.advance(301.0)

    result = manager.handle_event(_square_graph(), GraphEventType.EDGE_ADDITION)
    assert result is not None
    updated = manager.cached_centrality
    assert updated is not None

    assert dict(updated.betweenness) != initial_betweenness
    assert dict(updated.eigenvector) != initial_eigenvector
    assert dict(updated.pagerank) != initial_pagerank


@pytest.mark.test_recompute_after_event
def test_dynamic_centrality_edge_removal_event_triggers_recomputation() -> None:
    clock = _FakeClock(0.0)
    manager = DynamicCentralityManager(debounce_seconds=300.0, clock=clock)

    manager.recompute(_square_graph())
    initial_pagerank = dict(manager.cached_centrality.pagerank)

    clock.advance(301.0)

    result = manager.handle_event(_triangle_graph(), GraphEventType.EDGE_REMOVAL)
    assert result is not None
    assert dict(result.pagerank) != initial_pagerank


@pytest.mark.test_recompute_after_event
def test_dynamic_centrality_multiple_rapid_events_are_queued() -> None:
    clock = _FakeClock(0.0)
    manager = DynamicCentralityManager(debounce_seconds=300.0, clock=clock)

    manager.recompute(_triangle_graph())

    clock.advance(5.0)
    assert manager.handle_event(_triangle_graph(), GraphEventType.FACT_PROMOTION) is None

    clock.advance(5.0)
    assert manager.handle_event(_triangle_graph(), GraphEventType.EDGE_ADDITION) is None

    clock.advance(5.0)
    assert manager.handle_event(_triangle_graph(), GraphEventType.EDGE_REMOVAL) is None

    assert len(manager.pending_events) == 3
    assert manager.pending_events[0] == GraphEventType.FACT_PROMOTION
    assert manager.pending_events[1] == GraphEventType.EDGE_ADDITION
    assert manager.pending_events[2] == GraphEventType.EDGE_REMOVAL


@pytest.mark.test_recompute_after_event
def test_dynamic_centrality_recompute_clears_pending_events() -> None:
    clock = _FakeClock(0.0)
    manager = DynamicCentralityManager(debounce_seconds=300.0, clock=clock)

    manager.recompute(_triangle_graph())

    clock.advance(5.0)
    manager.handle_event(_triangle_graph(), GraphEventType.FACT_PROMOTION)
    assert len(manager.pending_events) == 1

    clock.advance(301.0)
    manager.handle_event(_triangle_graph(), GraphEventType.EDGE_ADDITION)
    assert len(manager.pending_events) == 0


@pytest.mark.test_recompute_after_event
def test_dynamic_centrality_invalidate_resets_state() -> None:
    clock = _FakeClock(0.0)
    manager = DynamicCentralityManager(debounce_seconds=300.0, clock=clock)

    manager.recompute(_triangle_graph())
    assert manager.cached_centrality is not None
    assert manager.last_compute_time >= 0.0

    clock.advance(5.0)
    manager.handle_event(_triangle_graph(), GraphEventType.FACT_PROMOTION)
    assert len(manager.pending_events) == 1

    manager.invalidate()
    assert manager.cached_centrality is None
    assert manager.last_compute_time == -float("inf")
    assert len(manager.pending_events) == 0


@pytest.mark.test_recompute_after_event
def test_dynamic_centrality_default_debounce_is_300_seconds() -> None:
    manager = DynamicCentralityManager()
    assert manager.debounce_seconds == 300.0


@pytest.mark.test_recompute_after_event
def test_dynamic_centrality_custom_debounce_value() -> None:
    manager = DynamicCentralityManager(debounce_seconds=60.0)
    assert manager.debounce_seconds == 60.0


@pytest.mark.test_recompute_after_event
def test_dynamic_centrality_initial_state_has_no_cache() -> None:
    manager = DynamicCentralityManager()
    assert manager.cached_centrality is None
    assert manager.last_compute_time == -float("inf")
    assert len(manager.pending_events) == 0
