"""Deterministic Bayesian network and causal inference utilities.

The helpers are intentionally dependency-light and infrastructure-free:
- Represents discrete Bayesian networks with explicit parent lists and CPT rows.
- Performs exact enumeration for observational and interventional queries.
- Applies ``do(...)`` interventions through graph/CPT surgery semantics.
- Provides a simple counterfactual-style query and back-door criterion checker.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from typing import Any, cast

ROOT_CPT_KEY = ""
DEFAULT_BINARY_STATES = ("0", "1")
PROBABILITY_TOLERANCE = 1.0e-9


@dataclass(frozen=True)
class BayesianNode:
    """A discrete Bayesian network node.

    Args:
        name: Variable name.
        states: Complete finite state space for the variable.
        parents: Parent variable names in CPT key order.
        cpt: Conditional probability table keyed by parent-state tuples.

    Raises:
        ValueError: If the state space or CPT rows are invalid.
    """

    name: str
    states: tuple[str, ...] = DEFAULT_BINARY_STATES
    parents: tuple[str, ...] = ()
    cpt: Mapping[tuple[str, ...], Mapping[str, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        if not name:
            raise ValueError("Bayesian node name must not be empty")

        states = tuple(str(state) for state in self.states)
        if not states:
            raise ValueError(f"{name} must define at least one state")
        if len(set(states)) != len(states):
            raise ValueError(f"{name} states must be unique")

        parents = tuple(str(parent).strip() for parent in self.parents)
        if any(not parent for parent in parents):
            raise ValueError(f"{name} parent names must not be empty")
        if len(set(parents)) != len(parents):
            raise ValueError(f"{name} parents must be unique")
        if name in parents:
            raise ValueError(f"{name} cannot be its own parent")

        normalized_cpt: dict[tuple[str, ...], dict[str, float]] = {}
        for parent_key, row in self.cpt.items():
            key = tuple(str(value) for value in parent_key)
            if len(key) != len(parents):
                raise ValueError(f"{name} CPT key {key!r} does not match parent count")
            normalized_cpt[key] = _normalize_probability_row(name, states, row)

        object.__setattr__(self, "name", name)
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "parents", parents)
        object.__setattr__(self, "cpt", normalized_cpt)

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> BayesianNode:
        """Build a node from a JSON-compatible record.

        CPT row keys are parent assignments in parent order. Root nodes use an empty
        key (``""``); multi-parent rows can use either ``"0,1"`` or
        ``"ParentA=0,ParentB=1"``.
        """

        name = str(record.get("name", "")).strip()
        states = tuple(str(state) for state in record.get("states", DEFAULT_BINARY_STATES))
        parents = tuple(str(parent) for parent in record.get("parents", ()))
        raw_cpt = record.get("cpt")
        if not isinstance(raw_cpt, Mapping):
            raise ValueError(f"{name or 'node'} must define a cpt mapping")

        cpt: dict[tuple[str, ...], dict[str, float]] = {}
        for raw_key, raw_row in raw_cpt.items():
            if not isinstance(raw_row, Mapping):
                raise ValueError(f"{name or 'node'} CPT row {raw_key!r} must be a mapping")
            key = _parse_parent_key(str(raw_key), parents)
            probability_row = cast(Mapping[Any, Any], raw_row)
            cpt[key] = {
                str(state): float(probability) for state, probability in probability_row.items()
            }

        return cls(name=name, states=states, parents=parents, cpt=cpt)

    def probability(self, assignment: Mapping[str, str]) -> float:
        """Return ``P(node = assignment[node] | parents)`` for a full assignment."""

        parent_key = tuple(assignment[parent] for parent in self.parents)
        state = assignment[self.name]
        return float(self.cpt[parent_key][state])

    def to_record(self) -> dict[str, Any]:
        """Serialize the node into a JSON-compatible record."""

        return {
            "name": self.name,
            "states": list(self.states),
            "parents": list(self.parents),
            "cpt": {_format_parent_key(key): dict(row) for key, row in self.cpt.items()},
        }


@dataclass(frozen=True)
class BayesianInferenceResult:
    """Discrete query distribution produced by exact enumeration."""

    query: str
    probabilities: dict[str, float]
    evidence: dict[str, str]
    interventions: dict[str, str]
    method: str

    def to_record(self) -> dict[str, Any]:
        """Serialize the inference result for API responses."""

        return {
            "query": self.query,
            "probabilities": {
                state: _rounded(probability) for state, probability in self.probabilities.items()
            },
            "evidence": dict(self.evidence),
            "interventions": dict(self.interventions),
            "method": self.method,
            "external_services_used": False,
        }


@dataclass(frozen=True)
class BackDoorCriterionResult:
    """Result of a simple back-door criterion check."""

    treatment: str
    outcome: str
    adjustment_set: tuple[str, ...]
    eligible: bool
    blocked_paths: tuple[tuple[str, ...], ...]
    open_paths: tuple[tuple[str, ...], ...]
    reason: str

    def to_record(self) -> dict[str, Any]:
        """Serialize the back-door result for API responses."""

        return {
            "treatment": self.treatment,
            "outcome": self.outcome,
            "adjustment_set": list(self.adjustment_set),
            "eligible": self.eligible,
            "blocked_paths": [list(path) for path in self.blocked_paths],
            "open_paths": [list(path) for path in self.open_paths],
            "reason": self.reason,
        }


@dataclass(frozen=True)
class CausalAnalysisResult:
    """Combined observational, interventional, counterfactual, and back-door output."""

    query: str
    evidence: dict[str, str]
    interventions: dict[str, str]
    observational: BayesianInferenceResult
    interventional: BayesianInferenceResult
    counterfactual: BayesianInferenceResult
    backdoor: BackDoorCriterionResult | None

    def to_record(self) -> dict[str, Any]:
        """Serialize the complete causal analysis for API responses."""

        return {
            "query": self.query,
            "evidence": dict(self.evidence),
            "interventions": dict(self.interventions),
            "observational": self.observational.to_record(),
            "interventional": self.interventional.to_record(),
            "counterfactual": self.counterfactual.to_record(),
            "backdoor": self.backdoor.to_record() if self.backdoor is not None else None,
            "external_services_used": False,
        }


@dataclass(frozen=True)
class DoCalculusResult:
    intervention_variable: str
    target_variable: str
    intervention_state: str
    causal_effect: dict[str, float]
    observational_distribution: dict[str, float]


@dataclass(frozen=True)
class ConfounderIdentificationResult:
    treatment: str
    outcome: str
    confounders: list[str]
    backdoor_paths: list[tuple[str, ...]]
    d_separated: bool


@dataclass(frozen=True)
class CounterfactualQueryResult:
    evidence: dict[str, str]
    intervention: dict[str, str]
    query: str
    factual_distribution: dict[str, float]
    counterfactual_distribution: dict[str, float]


@dataclass(frozen=True)
class BayesianNetwork:
    """A finite discrete Bayesian network with exact-enumeration inference."""

    nodes: tuple[BayesianNode, ...]
    _node_by_name: dict[str, BayesianNode] = field(init=False, repr=False)
    _children_by_name: dict[str, tuple[str, ...]] = field(init=False, repr=False)
    _topological_order: tuple[str, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.nodes:
            raise ValueError("BayesianNetwork requires at least one node")

        node_names = [node.name for node in self.nodes]
        if len(set(node_names)) != len(node_names):
            raise ValueError("BayesianNetwork node names must be unique")

        node_by_name = {node.name: node for node in self.nodes}
        for node in self.nodes:
            for parent in node.parents:
                if parent not in node_by_name:
                    raise ValueError(f"{node.name} parent {parent!r} is not defined")

        ordered_nodes = _topological_sort(tuple(self.nodes), node_by_name)
        ordered_names = tuple(node.name for node in ordered_nodes)
        children_by_name = _build_children_by_name(ordered_nodes)

        for node in ordered_nodes:
            _validate_complete_cpt(node, node_by_name)

        object.__setattr__(self, "nodes", ordered_nodes)
        object.__setattr__(self, "_node_by_name", node_by_name)
        object.__setattr__(self, "_children_by_name", children_by_name)
        object.__setattr__(self, "_topological_order", ordered_names)

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, Any]]) -> BayesianNetwork:
        """Build a network from JSON-compatible node records."""

        return cls(tuple(BayesianNode.from_record(record) for record in records))

    @property
    def variable_names(self) -> tuple[str, ...]:
        """Return variable names in topological order."""

        return self._topological_order

    def infer_distribution(
        self,
        query: str,
        evidence: Mapping[str, Any] | None = None,
        interventions: Mapping[str, Any] | None = None,
        *,
        method: str = "exact_enumeration",
    ) -> BayesianInferenceResult:
        """Infer ``P(query | evidence, do(interventions))`` by exact enumeration.

        Args:
            query: Variable to return a full distribution for.
            evidence: Observed variable assignments.
            interventions: Variables clamped by ``do(...)``. Intervened node CPTs are
                ignored during enumeration, matching graph surgery semantics.
            method: Label to include in serialized output.

        Returns:
            Query distribution normalized over all query states.

        Raises:
            ValueError: If variables/states are unknown, assignments conflict, or the
                conditioning event has zero probability.
        """

        query_name = str(query)
        if query_name not in self._node_by_name:
            raise ValueError(f"Unknown query variable {query_name!r}")

        normalized_evidence = self._normalize_assignment(evidence or {})
        normalized_interventions = self._normalize_assignment(interventions or {})
        _validate_no_conflicts(normalized_evidence, normalized_interventions)

        query_node = self._node_by_name[query_name]
        unnormalized: dict[str, float] = {}
        for state in query_node.states:
            if normalized_evidence.get(query_name, state) != state:
                unnormalized[state] = 0.0
                continue
            if normalized_interventions.get(query_name, state) != state:
                unnormalized[state] = 0.0
                continue

            fixed_assignments = dict(normalized_evidence)
            fixed_assignments.update(normalized_interventions)
            fixed_assignments[query_name] = state
            unnormalized[state] = self._total_probability(
                fixed_assignments, normalized_interventions
            )

        probabilities = _normalize_distribution(unnormalized)
        return BayesianInferenceResult(
            query=query_name,
            probabilities=probabilities,
            evidence=normalized_evidence,
            interventions=normalized_interventions,
            method=method,
        )

    def check_backdoor_criterion(
        self,
        treatment: str,
        outcome: str,
        adjustment_set: Iterable[str] | None = None,
    ) -> BackDoorCriterionResult:
        """Check whether an adjustment set blocks common back-door paths.

        The helper rejects treatment/outcome adjustments and descendants of the treatment,
        then evaluates all simple paths that start with an arrow into the treatment. A path
        is blocked with standard collider/non-collider d-separation rules.
        """

        treatment_name = str(treatment)
        outcome_name = str(outcome)
        if treatment_name not in self._node_by_name:
            raise ValueError(f"Unknown treatment variable {treatment_name!r}")
        if outcome_name not in self._node_by_name:
            raise ValueError(f"Unknown outcome variable {outcome_name!r}")
        if treatment_name == outcome_name:
            raise ValueError("treatment and outcome must be different variables")

        adjustment = tuple(sorted({str(variable) for variable in adjustment_set or ()}))
        unknown_adjustments = [
            variable for variable in adjustment if variable not in self._node_by_name
        ]
        if unknown_adjustments:
            raise ValueError(f"Unknown adjustment variables: {unknown_adjustments}")

        invalid_adjustments = {treatment_name, outcome_name}.intersection(adjustment)
        treatment_descendants = self._descendants(treatment_name)
        descendant_adjustments = treatment_descendants.intersection(adjustment)

        backdoor_paths = tuple(
            path
            for path in self._simple_paths(treatment_name, outcome_name)
            if len(path) > 1 and path[1] in self._node_by_name[treatment_name].parents
        )
        open_paths: list[tuple[str, ...]] = []
        blocked_paths: list[tuple[str, ...]] = []
        for path in backdoor_paths:
            if self._path_is_active(path, set(adjustment)):
                open_paths.append(path)
            else:
                blocked_paths.append(path)

        reason = "all_backdoor_paths_blocked"
        eligible = not open_paths
        if invalid_adjustments:
            eligible = False
            reason = "adjustment_set_contains_treatment_or_outcome"
        elif descendant_adjustments:
            eligible = False
            reason = "adjustment_set_contains_descendant_of_treatment"
        elif open_paths:
            reason = "open_backdoor_paths_remain"

        return BackDoorCriterionResult(
            treatment=treatment_name,
            outcome=outcome_name,
            adjustment_set=adjustment,
            eligible=eligible,
            blocked_paths=tuple(blocked_paths),
            open_paths=tuple(open_paths),
            reason=reason,
        )

    def _normalize_assignment(self, assignment: Mapping[str, Any]) -> dict[str, str]:
        normalized: dict[str, str] = {}
        for raw_variable, raw_state in assignment.items():
            variable = str(raw_variable)
            state = str(raw_state)
            if variable not in self._node_by_name:
                raise ValueError(f"Unknown variable {variable!r}")
            if state not in self._node_by_name[variable].states:
                raise ValueError(f"Unknown state {state!r} for variable {variable!r}")
            normalized[variable] = state
        return normalized

    def _total_probability(
        self,
        fixed_assignments: Mapping[str, str],
        interventions: Mapping[str, str],
    ) -> float:
        remaining_nodes = [
            self._node_by_name[name]
            for name in self._topological_order
            if name not in fixed_assignments
        ]
        if not remaining_nodes:
            return self._joint_probability(dict(fixed_assignments), interventions)

        total = 0.0
        remaining_states = [node.states for node in remaining_nodes]
        for state_values in product(*remaining_states):
            assignment = dict(fixed_assignments)
            assignment.update(
                {
                    node.name: state
                    for node, state in zip(remaining_nodes, state_values, strict=True)
                }
            )
            total += self._joint_probability(assignment, interventions)
        return total

    def _joint_probability(
        self,
        assignment: Mapping[str, str],
        interventions: Mapping[str, str],
    ) -> float:
        probability = 1.0
        for node in self.nodes:
            if node.name in interventions:
                continue
            probability *= node.probability(assignment)
        return probability

    def _descendants(self, variable: str) -> set[str]:
        descendants: set[str] = set()
        stack = list(self._children_by_name[variable])
        while stack:
            child = stack.pop()
            if child in descendants:
                continue
            descendants.add(child)
            stack.extend(self._children_by_name[child])
        return descendants

    def _simple_paths(self, start: str, end: str) -> tuple[tuple[str, ...], ...]:
        adjacency = self._undirected_adjacency()
        paths: list[tuple[str, ...]] = []

        def visit(current: str, path: tuple[str, ...]) -> None:
            if current == end:
                paths.append(path)
                return
            for neighbor in sorted(adjacency[current]):
                if neighbor in path:
                    continue
                visit(neighbor, (*path, neighbor))

        visit(start, (start,))
        return tuple(paths)

    def _path_is_active(self, path: Sequence[str], conditioned: set[str]) -> bool:
        for index in range(1, len(path) - 1):
            previous_node = path[index - 1]
            node = path[index]
            next_node = path[index + 1]
            is_collider = self._has_edge(previous_node, node) and self._has_edge(next_node, node)
            if is_collider:
                if node not in conditioned and self._descendants(node).isdisjoint(conditioned):
                    return False
            elif node in conditioned:
                return False
        return True

    def _has_edge(self, source: str, target: str) -> bool:
        return target in self._children_by_name[source]

    def _undirected_adjacency(self) -> dict[str, set[str]]:
        adjacency: dict[str, set[str]] = {name: set() for name in self._topological_order}
        for node in self.nodes:
            for parent in node.parents:
                adjacency[node.name].add(parent)
                adjacency[parent].add(node.name)
        return adjacency


def run_causal_analysis(
    network: BayesianNetwork,
    query: str,
    evidence: Mapping[str, Any] | None = None,
    interventions: Mapping[str, Any] | None = None,
    *,
    treatment: str | None = None,
    outcome: str | None = None,
    adjustment_set: Iterable[str] | None = None,
) -> CausalAnalysisResult:
    """Run observational, interventional, counterfactual, and back-door analysis."""

    normalized_evidence = network._normalize_assignment(evidence or {})
    normalized_interventions = network._normalize_assignment(interventions or {})
    interventional_evidence = _evidence_without_intervened_variables(
        normalized_evidence,
        normalized_interventions,
    )
    inferred_treatment = treatment or _single_intervention_variable(normalized_interventions)
    inferred_outcome = outcome or str(query)

    observational = network.infer_distribution(
        query,
        normalized_evidence,
        method="observational_exact_enumeration",
    )
    interventional = network.infer_distribution(
        query,
        interventional_evidence,
        normalized_interventions,
        method="interventional_exact_enumeration",
    )
    counterfactual = counterfactual_distribution(
        network,
        query,
        normalized_evidence,
        normalized_interventions,
    )
    backdoor = None
    if inferred_treatment is not None:
        backdoor = network.check_backdoor_criterion(
            inferred_treatment,
            inferred_outcome,
            adjustment_set or (),
        )

    return CausalAnalysisResult(
        query=str(query),
        evidence=normalized_evidence,
        interventions=normalized_interventions,
        observational=observational,
        interventional=interventional,
        counterfactual=counterfactual,
        backdoor=backdoor,
    )


def counterfactual_distribution(
    network: BayesianNetwork,
    query: str,
    evidence: Mapping[str, Any] | None,
    interventions: Mapping[str, Any],
) -> BayesianInferenceResult:
    """Return a counterfactual-style post-intervention distribution.

    Evidence on intervened variables is ignored, while all other evidence is retained.
    This deterministic helper covers the common query shape: given observations, what
    would the query distribution be under ``do(intervention)``?
    """

    normalized_evidence = network._normalize_assignment(evidence or {})
    normalized_interventions = network._normalize_assignment(interventions)
    counterfactual_evidence = _evidence_without_intervened_variables(
        normalized_evidence,
        normalized_interventions,
    )
    return network.infer_distribution(
        query,
        counterfactual_evidence,
        normalized_interventions,
        method="counterfactual_exact_enumeration",
    )


def check_backdoor_criterion(
    network: BayesianNetwork,
    treatment: str,
    outcome: str,
    adjustment_set: Iterable[str] | None = None,
) -> BackDoorCriterionResult:
    """Convenience wrapper for ``BayesianNetwork.check_backdoor_criterion``."""

    return network.check_backdoor_criterion(treatment, outcome, adjustment_set)


class BayesianDoCalculus:
    """Object-oriented facade for deterministic do-calculus helpers."""

    def __init__(self, network: BayesianNetwork) -> None:
        if not isinstance(network, BayesianNetwork):
            raise ValueError("BayesianDoCalculus requires a BayesianNetwork")
        self.network = network

    def do_operator(
        self,
        *,
        intervention_variable: str,
        target_variable: str,
        intervention_state: str | None = None,
    ) -> DoCalculusResult:
        if intervention_variable == target_variable:
            raise ValueError("intervention and target variables must be different")
        self._require_variable(intervention_variable)
        self._require_variable(target_variable)
        state = intervention_state or self.network._node_by_name[intervention_variable].states[0]
        causal = self.network.infer_distribution(
            target_variable,
            interventions={intervention_variable: state},
            method="do_calculus_graph_surgery",
        )
        observational = self.network.infer_distribution(target_variable)
        return DoCalculusResult(
            intervention_variable=intervention_variable,
            target_variable=target_variable,
            intervention_state=state,
            causal_effect=causal.probabilities,
            observational_distribution=observational.probabilities,
        )

    def identify_confounders(
        self,
        *,
        treatment: str,
        outcome: str,
    ) -> ConfounderIdentificationResult:
        self._require_variable(treatment)
        self._require_variable(outcome)
        if treatment == outcome:
            raise ValueError("treatment and outcome must be different variables")
        backdoor = self.network.check_backdoor_criterion(treatment, outcome, ())
        ancestors_treatment = _ancestors(self.network, treatment)
        ancestors_outcome = _ancestors(self.network, outcome)
        confounders = sorted(ancestors_treatment.intersection(ancestors_outcome))
        simple_paths = self.network._simple_paths(treatment, outcome)
        active_paths = [path for path in simple_paths if self.network._path_is_active(path, set())]
        return ConfounderIdentificationResult(
            treatment=treatment,
            outcome=outcome,
            confounders=confounders,
            backdoor_paths=list(backdoor.open_paths or backdoor.blocked_paths),
            d_separated=not active_paths,
        )

    def compute_counterfactual(
        self,
        *,
        evidence: Mapping[str, Any],
        intervention: Mapping[str, Any],
        query: str,
    ) -> CounterfactualQueryResult:
        self._require_variable(query)
        normalized_evidence = self.network._normalize_assignment(evidence)
        normalized_intervention = self.network._normalize_assignment(intervention)
        factual = self.network.infer_distribution(query, normalized_evidence)
        counterfactual = counterfactual_distribution(
            self.network,
            query,
            normalized_evidence,
            normalized_intervention,
        )
        return CounterfactualQueryResult(
            evidence=normalized_evidence,
            intervention=normalized_intervention,
            query=query,
            factual_distribution=factual.probabilities,
            counterfactual_distribution=counterfactual.probabilities,
        )

    def _require_variable(self, variable: str) -> None:
        if variable not in self.network._node_by_name:
            raise ValueError(f"Unknown variable {variable!r}")


def _ancestors(network: BayesianNetwork, variable: str) -> set[str]:
    found: set[str] = set()
    stack = list(network._node_by_name[variable].parents)
    while stack:
        parent = stack.pop()
        if parent in found:
            continue
        found.add(parent)
        stack.extend(network._node_by_name[parent].parents)
    return found


def _topological_sort(
    nodes: tuple[BayesianNode, ...],
    node_by_name: Mapping[str, BayesianNode],
) -> tuple[BayesianNode, ...]:
    ordered: list[BayesianNode] = []
    temporary: set[str] = set()
    permanent: set[str] = set()

    def visit(node: BayesianNode) -> None:
        if node.name in permanent:
            return
        if node.name in temporary:
            raise ValueError("BayesianNetwork graph must be acyclic")
        temporary.add(node.name)
        for parent in node.parents:
            visit(node_by_name[parent])
        temporary.remove(node.name)
        permanent.add(node.name)
        ordered.append(node)

    for node in nodes:
        visit(node)
    return tuple(ordered)


def _build_children_by_name(nodes: Iterable[BayesianNode]) -> dict[str, tuple[str, ...]]:
    child_sets: dict[str, set[str]] = {node.name: set() for node in nodes}
    for node in nodes:
        for parent in node.parents:
            child_sets[parent].add(node.name)
    return {name: tuple(sorted(children)) for name, children in child_sets.items()}


def _validate_complete_cpt(
    node: BayesianNode,
    node_by_name: Mapping[str, BayesianNode],
) -> None:
    parent_state_spaces = [node_by_name[parent].states for parent in node.parents]
    expected_keys = set(product(*parent_state_spaces)) if parent_state_spaces else {()}
    actual_keys = set(node.cpt)
    if actual_keys != expected_keys:
        missing_keys = sorted(expected_keys.difference(actual_keys))
        extra_keys = sorted(actual_keys.difference(expected_keys))
        raise ValueError(
            f"{node.name} CPT rows do not match parent state space; "
            f"missing={missing_keys}, extra={extra_keys}"
        )


def _normalize_probability_row(
    node_name: str,
    states: tuple[str, ...],
    row: Mapping[str, float],
) -> dict[str, float]:
    probabilities = {str(state): float(probability) for state, probability in row.items()}
    if set(probabilities) != set(states):
        raise ValueError(f"{node_name} CPT rows must contain exactly the node states")
    for state, probability in probabilities.items():
        if probability < 0.0 or probability > 1.0:
            raise ValueError(f"{node_name} probability for {state!r} must be between 0 and 1")
    total = sum(probabilities.values())
    if abs(total - 1.0) > PROBABILITY_TOLERANCE:
        raise ValueError(f"{node_name} CPT row probabilities must sum to 1.0")
    return probabilities


def _normalize_distribution(probabilities: Mapping[str, float]) -> dict[str, float]:
    total = sum(probabilities.values())
    if total <= 0.0:
        raise ValueError("Evidence has zero probability under the network")
    return {state: probability / total for state, probability in probabilities.items()}


def _validate_no_conflicts(
    evidence: Mapping[str, str],
    interventions: Mapping[str, str],
) -> None:
    conflicts = [
        variable
        for variable, evidence_state in evidence.items()
        if variable in interventions and interventions[variable] != evidence_state
    ]
    if conflicts:
        raise ValueError(f"Evidence conflicts with interventions for variables: {conflicts}")


def _evidence_without_intervened_variables(
    evidence: Mapping[str, str],
    interventions: Mapping[str, str],
) -> dict[str, str]:
    return {
        variable: state for variable, state in evidence.items() if variable not in interventions
    }


def _single_intervention_variable(interventions: Mapping[str, str]) -> str | None:
    if len(interventions) != 1:
        return None
    return next(iter(interventions))


def _parse_parent_key(raw_key: str, parents: tuple[str, ...]) -> tuple[str, ...]:
    if not parents:
        if raw_key in {ROOT_CPT_KEY, "root", "ROOT", "()"}:
            return ()
        raise ValueError("Root CPT rows must use an empty key")
    if "=" in raw_key:
        assignments = {}
        for segment in raw_key.split(","):
            name, _, value = segment.partition("=")
            assignments[name.strip()] = value.strip()
        missing_parents = [parent for parent in parents if parent not in assignments]
        if missing_parents:
            raise ValueError(f"CPT row key {raw_key!r} misses parents {missing_parents}")
        return tuple(assignments[parent] for parent in parents)
    values = tuple(value.strip() for value in raw_key.split(","))
    if len(values) != len(parents):
        raise ValueError(f"CPT row key {raw_key!r} does not match parent count")
    return values


def _format_parent_key(parent_key: tuple[str, ...]) -> str:
    return ROOT_CPT_KEY if not parent_key else ",".join(parent_key)


def _rounded(value: float) -> float:
    return round(float(value), 10)
