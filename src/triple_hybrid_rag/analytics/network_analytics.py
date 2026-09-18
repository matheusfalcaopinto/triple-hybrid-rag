"""Deterministic network centrality and contagion analytics.

The engine is intentionally dependency-light and infrastructure-free:
- Represents small unweighted graphs with explicit node and edge tuples.
- Computes betweenness centrality, eigenvector centrality, and PageRank locally.
- Simulates SIR contagion with a local seeded random generator until convergence.
- Dynamically recomputes centrality metrics on graph mutation events with configurable
  debounce to prevent thrashing from rapid successive events.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum, auto
from random import Random
from typing import Any

DEFAULT_PAGERANK_DAMPING = 0.85
DEFAULT_MAX_ITERATIONS = 100
DEFAULT_TOLERANCE = 1.0e-9
DEFAULT_SIR_SEED = 42
DEFAULT_SIR_INFECTION_PROBABILITY = 0.4
DEFAULT_SIR_RECOVERY_PROBABILITY = 0.3
DEFAULT_SIR_INITIAL_INFECTED = 1
DEFAULT_SIR_MAX_STEPS = 100


@dataclass(frozen=True)
class NetworkGraph:
    """A dependency-light unweighted network graph.

    Args:
        nodes: Unique node identifiers.
        edges: Ordered source/target pairs.
        directed: Whether edge direction should be preserved.

    Raises:
        ValueError: If nodes or edges are invalid.
    """

    nodes: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]
    directed: bool = True
    _out_neighbors: dict[str, tuple[str, ...]] = field(init=False, repr=False)
    _in_neighbors: dict[str, tuple[str, ...]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        nodes = tuple(str(node).strip() for node in self.nodes)
        if not nodes:
            raise ValueError("NetworkGraph requires at least one node")
        if any(not node for node in nodes):
            raise ValueError("NetworkGraph node names must not be empty")
        if len(set(nodes)) != len(nodes):
            raise ValueError("NetworkGraph node names must be unique")

        node_set = set(nodes)
        edges: list[tuple[str, str]] = []
        for source, target in self.edges:
            normalized_source = str(source).strip()
            normalized_target = str(target).strip()
            if not normalized_source or not normalized_target:
                raise ValueError("NetworkGraph edge endpoints must not be empty")
            if normalized_source not in node_set or normalized_target not in node_set:
                raise ValueError(
                    f"NetworkGraph edge ({normalized_source!r}, {normalized_target!r}) "
                    "references an unknown node"
                )
            edges.append((normalized_source, normalized_target))

        out_neighbors = {node: set[str]() for node in nodes}
        in_neighbors = {node: set[str]() for node in nodes}
        for source, target in edges:
            out_neighbors[source].add(target)
            in_neighbors[target].add(source)
            if not self.directed and source != target:
                out_neighbors[target].add(source)
                in_neighbors[source].add(target)

        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "edges", tuple(edges))
        object.__setattr__(
            self,
            "_out_neighbors",
            {node: tuple(sorted(neighbors)) for node, neighbors in out_neighbors.items()},
        )
        object.__setattr__(
            self,
            "_in_neighbors",
            {node: tuple(sorted(neighbors)) for node, neighbors in in_neighbors.items()},
        )

    @classmethod
    def from_records(
        cls,
        nodes: Iterable[Any],
        edges: Iterable[Mapping[str, Any] | Sequence[Any]],
        *,
        directed: bool = True,
    ) -> NetworkGraph:
        """Build a graph from JSON-compatible node and edge records."""

        normalized_edges: list[tuple[str, str]] = []
        for edge in edges:
            if isinstance(edge, Mapping):
                source = edge.get("source")
                target = edge.get("target")
            else:
                if len(edge) != 2:
                    raise ValueError("edge sequences must contain exactly source and target")
                source, target = edge
            normalized_edges.append((str(source), str(target)))
        return cls(
            nodes=tuple(str(node) for node in nodes),
            edges=tuple(normalized_edges),
            directed=directed,
        )

    @property
    def node_count(self) -> int:
        """Return the number of nodes in the graph."""

        return len(self.nodes)

    def out_neighbors(self, node: str) -> tuple[str, ...]:
        """Return normalized outgoing neighbors for a node."""

        return self._out_neighbors[node]

    def in_neighbors(self, node: str) -> tuple[str, ...]:
        """Return normalized incoming neighbors for a node."""

        return self._in_neighbors[node]


@dataclass(frozen=True)
class NetworkCentralityResult:
    """Centrality metrics for every graph node."""

    graph: NetworkGraph
    betweenness: dict[str, float]
    eigenvector: dict[str, float]
    pagerank: dict[str, float]
    iterations: dict[str, int]

    def to_record(self) -> dict[str, Any]:
        """Serialize centrality metrics for API responses."""

        return {
            "node_count": self.graph.node_count,
            "edge_count": len(self.graph.edges),
            "directed": self.graph.directed,
            "betweenness": _rounded_mapping(self.betweenness),
            "eigenvector": _rounded_mapping(self.eigenvector),
            "pagerank": _rounded_mapping(self.pagerank),
            "iterations": dict(self.iterations),
            "external_services_used": False,
        }


@dataclass(frozen=True)
class SIRSimulationConfig:
    """Configuration for a seeded SIR contagion simulation."""

    infection_probability: float = DEFAULT_SIR_INFECTION_PROBABILITY
    recovery_probability: float = DEFAULT_SIR_RECOVERY_PROBABILITY
    initial_infected_count: int = DEFAULT_SIR_INITIAL_INFECTED
    max_steps: int = DEFAULT_SIR_MAX_STEPS
    seed: int = DEFAULT_SIR_SEED

    def __post_init__(self) -> None:
        _validate_probability(self.infection_probability, "infection_probability")
        _validate_probability(self.recovery_probability, "recovery_probability")
        _validate_minimum_int(self.initial_infected_count, "initial_infected_count", minimum=1)
        _validate_minimum_int(self.max_steps, "max_steps", minimum=1)


@dataclass(frozen=True)
class SIRSimulationResult:
    """Converged SIR contagion trajectory."""

    config: SIRSimulationConfig
    initial_infected: tuple[str, ...]
    trajectory: tuple[dict[str, int], ...]
    recovered_nodes: tuple[str, ...]
    infected_nodes: tuple[str, ...]
    susceptible_nodes: tuple[str, ...]
    converged: bool

    def to_record(self) -> dict[str, Any]:
        """Serialize the contagion result for API responses."""

        return {
            "model": "sir",
            "seed": self.config.seed,
            "infection_probability": _rounded(self.config.infection_probability),
            "recovery_probability": _rounded(self.config.recovery_probability),
            "initial_infected": list(self.initial_infected),
            "steps": len(self.trajectory) - 1,
            "converged": self.converged,
            "trajectory": [dict(step) for step in self.trajectory],
            "final_counts": dict(self.trajectory[-1]),
            "final_nodes": {
                "susceptible": list(self.susceptible_nodes),
                "infected": list(self.infected_nodes),
                "recovered": list(self.recovered_nodes),
            },
            "external_services_used": False,
        }


@dataclass(frozen=True)
class NetworkAnalyticsResult:
    """Combined centrality and SIR analytics output."""

    centrality: NetworkCentralityResult
    sir: SIRSimulationResult

    def to_record(self) -> dict[str, Any]:
        """Serialize complete network analytics output."""

        return {
            "centrality": self.centrality.to_record(),
            "sir": self.sir.to_record(),
            "external_services_used": False,
        }


def run_network_analytics(
    graph: NetworkGraph,
    sir_config: SIRSimulationConfig | None = None,
    *,
    damping: float = DEFAULT_PAGERANK_DAMPING,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    tolerance: float = DEFAULT_TOLERANCE,
) -> NetworkAnalyticsResult:
    """Run centrality metrics and SIR contagion for a graph."""

    return NetworkAnalyticsResult(
        centrality=compute_centrality(
            graph,
            damping=damping,
            max_iterations=max_iterations,
            tolerance=tolerance,
        ),
        sir=simulate_sir(graph, sir_config or SIRSimulationConfig()),
    )


def compute_centrality(
    graph: NetworkGraph,
    *,
    damping: float = DEFAULT_PAGERANK_DAMPING,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    tolerance: float = DEFAULT_TOLERANCE,
) -> NetworkCentralityResult:
    """Compute betweenness, eigenvector centrality, and PageRank."""

    _validate_probability(damping, "damping")
    _validate_minimum_int(max_iterations, "max_iterations", minimum=1)
    if tolerance <= 0.0:
        raise ValueError("tolerance must be greater than 0.0")

    eigenvector, eigenvector_iterations = _eigenvector_centrality(graph, max_iterations, tolerance)
    pagerank, pagerank_iterations = _pagerank(graph, damping, max_iterations, tolerance)
    return NetworkCentralityResult(
        graph=graph,
        betweenness=_betweenness_centrality(graph),
        eigenvector=eigenvector,
        pagerank=pagerank,
        iterations={"eigenvector": eigenvector_iterations, "pagerank": pagerank_iterations},
    )


def simulate_sir(
    graph: NetworkGraph,
    config: SIRSimulationConfig | None = None,
) -> SIRSimulationResult:
    """Simulate SIR contagion until no infected nodes remain or max steps is reached."""

    simulation_config = config or SIRSimulationConfig()
    if simulation_config.initial_infected_count > graph.node_count:
        raise ValueError("initial_infected_count cannot exceed graph node count")

    rng = Random(simulation_config.seed)
    initial_infected = tuple(
        sorted(rng.sample(list(graph.nodes), simulation_config.initial_infected_count))
    )
    susceptible = set(graph.nodes) - set(initial_infected)
    infected = set(initial_infected)
    recovered: set[str] = set()
    trajectory = [_sir_counts(susceptible, infected, recovered)]

    for _step in range(simulation_config.max_steps):
        if not infected:
            break

        newly_infected: set[str] = set()
        newly_recovered: set[str] = set()
        for node in sorted(infected):
            for neighbor in graph.out_neighbors(node):
                if (
                    neighbor in susceptible
                    and rng.random() < simulation_config.infection_probability
                ):
                    newly_infected.add(neighbor)
            if rng.random() < simulation_config.recovery_probability:
                newly_recovered.add(node)

        susceptible.difference_update(newly_infected)
        infected.update(newly_infected)
        infected.difference_update(newly_recovered)
        recovered.update(newly_recovered)
        trajectory.append(_sir_counts(susceptible, infected, recovered))

    return SIRSimulationResult(
        config=simulation_config,
        initial_infected=initial_infected,
        trajectory=tuple(trajectory),
        recovered_nodes=tuple(sorted(recovered)),
        infected_nodes=tuple(sorted(infected)),
        susceptible_nodes=tuple(sorted(susceptible)),
        converged=not infected,
    )


def _betweenness_centrality(graph: NetworkGraph) -> dict[str, float]:
    scores = dict.fromkeys(graph.nodes, 0.0)
    for source in graph.nodes:
        stack: list[str] = []
        predecessors: dict[str, list[str]] = {node: [] for node in graph.nodes}
        sigma = dict.fromkeys(graph.nodes, 0.0)
        sigma[source] = 1.0
        distance = dict.fromkeys(graph.nodes, -1)
        distance[source] = 0
        queue: deque[str] = deque([source])

        while queue:
            node = queue.popleft()
            stack.append(node)
            for neighbor in graph.out_neighbors(node):
                if distance[neighbor] < 0:
                    queue.append(neighbor)
                    distance[neighbor] = distance[node] + 1
                if distance[neighbor] == distance[node] + 1:
                    sigma[neighbor] += sigma[node]
                    predecessors[neighbor].append(node)

        dependency = dict.fromkeys(graph.nodes, 0.0)
        while stack:
            node = stack.pop()
            for predecessor in predecessors[node]:
                if sigma[node] > 0.0:
                    share = sigma[predecessor] / sigma[node]
                    dependency[predecessor] += share * (1.0 + dependency[node])
            if node != source:
                scores[node] += dependency[node]

    if not graph.directed:
        scores = {node: score / 2.0 for node, score in scores.items()}

    scale = _betweenness_scale(graph.node_count, graph.directed)
    return {node: score * scale for node, score in scores.items()}


def _eigenvector_centrality(
    graph: NetworkGraph,
    max_iterations: int,
    tolerance: float,
) -> tuple[dict[str, float], int]:
    scores = dict.fromkeys(graph.nodes, 1.0 / graph.node_count)
    for iteration in range(1, max_iterations + 1):
        next_scores = dict.fromkeys(graph.nodes, 0.0)
        for node in graph.nodes:
            neighbors = graph.in_neighbors(node) if graph.directed else graph.out_neighbors(node)
            next_scores[node] = sum(scores[neighbor] for neighbor in neighbors)
        norm = sum(value * value for value in next_scores.values()) ** 0.5
        if norm == 0.0:
            next_scores = dict.fromkeys(graph.nodes, 1.0 / graph.node_count)
        else:
            next_scores = {node: value / norm for node, value in next_scores.items()}
        if _l1_delta(scores, next_scores) < tolerance:
            return next_scores, iteration
        scores = next_scores
    return scores, max_iterations


def _pagerank(
    graph: NetworkGraph,
    damping: float,
    max_iterations: int,
    tolerance: float,
) -> tuple[dict[str, float], int]:
    scores = dict.fromkeys(graph.nodes, 1.0 / graph.node_count)
    teleport = (1.0 - damping) / graph.node_count
    for iteration in range(1, max_iterations + 1):
        dangling_share = sum(scores[node] for node in graph.nodes if not graph.out_neighbors(node))
        next_scores: dict[str, float] = {}
        for node in graph.nodes:
            inbound_score = 0.0
            for predecessor in graph.in_neighbors(node):
                out_degree = len(graph.out_neighbors(predecessor))
                if out_degree:
                    inbound_score += scores[predecessor] / out_degree
            next_scores[node] = teleport + damping * (
                inbound_score + dangling_share / graph.node_count
            )
        next_scores = _normalize(next_scores)
        if _l1_delta(scores, next_scores) < tolerance:
            return next_scores, iteration
        scores = next_scores
    return _normalize(scores), max_iterations


def _sir_counts(
    susceptible: set[str],
    infected: set[str],
    recovered: set[str],
) -> dict[str, int]:
    return {
        "susceptible": len(susceptible),
        "infected": len(infected),
        "recovered": len(recovered),
    }


def _betweenness_scale(node_count: int, directed: bool) -> float:
    if node_count <= 2:
        return 1.0
    if directed:
        return 1.0 / ((node_count - 1) * (node_count - 2))
    return 2.0 / ((node_count - 1) * (node_count - 2))


def _normalize(scores: Mapping[str, float]) -> dict[str, float]:
    total = sum(scores.values())
    if total == 0.0:
        uniform = 1.0 / len(scores)
        return dict.fromkeys(scores, uniform)
    return {node: value / total for node, value in scores.items()}


def _l1_delta(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    return sum(abs(left[node] - right[node]) for node in left)


def _validate_probability(value: float, name: str) -> None:
    if not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{name} must be between 0.0 and 1.0")


def _validate_minimum_int(value: int, name: str, *, minimum: int) -> None:
    if int(value) < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _rounded_mapping(values: Mapping[str, float]) -> dict[str, float]:
    return {key: _rounded(value) for key, value in values.items()}


def _rounded(value: float) -> float:
    return round(float(value), 10)


class NetworkCentrality:
    """Compatibility facade for centrality and SIR network analytics."""

    def __init__(
        self,
        graph: NetworkGraph,
        sir_config: SIRSimulationConfig | None = None,
        *,
        enabled: bool = True,
    ) -> None:
        self.graph = graph
        self.sir_config = sir_config or SIRSimulationConfig()
        self.enabled = enabled

    def betweenness(self) -> dict[str, float]:
        if not self.enabled:
            return {}
        return compute_centrality(self.graph).betweenness

    def eigenvector(self) -> dict[str, float]:
        if not self.enabled:
            return {}
        return compute_centrality(self.graph).eigenvector

    def pagerank(self) -> dict[str, float]:
        if not self.enabled:
            return {}
        return compute_centrality(self.graph).pagerank

    def sir_contagion(self) -> dict[str, Any]:
        if not self.enabled:
            return self._degraded()
        return simulate_sir(self.graph, self.sir_config).to_record()

    def compute_all_centrality(self) -> dict[str, Any]:
        if not self.enabled:
            return self._degraded()
        return compute_centrality(self.graph).to_record()

    def run_full_analysis(self) -> dict[str, Any]:
        if not self.enabled:
            return self._degraded()
        return run_network_analytics(self.graph, self.sir_config).to_record()

    @staticmethod
    def _degraded() -> dict[str, Any]:
        return {"status": "degraded", "empty": True, "external_services_used": False}


class GraphEventType(Enum):
    """Event types that can trigger dynamic centrality recomputation."""

    FACT_PROMOTION = auto()
    EDGE_ADDITION = auto()
    EDGE_REMOVAL = auto()


@dataclass
class DynamicCentralityManager:
    """Manages event-triggered centrality recomputation with debounce.

    Caches the most recent NetworkCentralityResult and only recomputes
    when an event arrives outside the debounce window. This prevents
    thrashing from rapid successive graph mutation events.

    Args:
        debounce_seconds: Minimum seconds between recomputations (default 300).
        clock: Injectable time source for deterministic testing.
    """

    debounce_seconds: float = 300.0
    clock: Callable[[], float] = time.monotonic
    _last_compute_time: float = field(default=-float("inf"), init=False)
    _cached_result: NetworkCentralityResult | None = field(default=None, init=False)
    _event_queue: list[GraphEventType] = field(default_factory=list, init=False)

    def handle_event(
        self,
        graph: NetworkGraph,
        event_type: GraphEventType,
        *,
        damping: float = DEFAULT_PAGERANK_DAMPING,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        tolerance: float = DEFAULT_TOLERANCE,
    ) -> NetworkCentralityResult | None:
        """Process a graph mutation event.

        If the event falls within the debounce window, it is queued and
        no recomputation occurs. Otherwise, centrality is recomputed and
        cached for future queries.

        Args:
            graph: The graph to compute centrality on.
            event_type: The type of event that triggered the recomputation.
            damping: PageRank damping factor.
            max_iterations: Maximum iterations for iterative methods.
            tolerance: Convergence tolerance.

        Returns:
            The recomputed NetworkCentralityResult, or None if debounced.
        """
        self._event_queue.append(event_type)
        now = self.clock()
        if now - self._last_compute_time < self.debounce_seconds:
            return None

        return self.recompute(
            graph,
            damping=damping,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )

    def recompute(
        self,
        graph: NetworkGraph,
        *,
        damping: float = DEFAULT_PAGERANK_DAMPING,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        tolerance: float = DEFAULT_TOLERANCE,
    ) -> NetworkCentralityResult:
        """Force recomputation of centrality, ignoring the debounce window.

        Args:
            graph: The graph to compute centrality on.
            damping: PageRank damping factor.
            max_iterations: Maximum iterations for iterative methods.
            tolerance: Convergence tolerance.

        Returns:
            The recomputed NetworkCentralityResult.
        """
        self._last_compute_time = self.clock()
        self._cached_result = compute_centrality(
            graph,
            damping=damping,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )
        self._event_queue.clear()
        return self._cached_result

    @property
    def cached_centrality(self) -> NetworkCentralityResult | None:
        """Return the most recently computed centrality result, if any."""
        return self._cached_result

    @property
    def last_compute_time(self) -> float:
        """Return the monotonic timestamp of the last recomputation."""
        return self._last_compute_time

    @property
    def pending_events(self) -> tuple[GraphEventType, ...]:
        """Return a snapshot of queued (debounced) events."""
        return tuple(self._event_queue)

    def invalidate(self) -> None:
        """Reset the manager to a fresh state without a cached result."""
        self._last_compute_time = -float("inf")
        self._cached_result = None
        self._event_queue.clear()
