"""Deterministic Nash equilibrium computation for 2-player normal-form games.

The engine is intentionally dependency-light and infrastructure-free:
- Uses numpy for linear algebra and support enumeration.
- Tries to use nashpy if available for verified equilibrium computation.
- Falls back to a pure support-enumeration solver when nashpy is absent.
- Returns equilibria as strategy profiles with expected-payoff analysis.
"""

from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

_NASHPY_AVAILABLE = importlib.util.find_spec("nashpy") is not None
_DEFAULT_ATOL = 1e-8
_DEFAULT_MAX_PURE_PROB = 0.9999


@dataclass(frozen=True)
class StrategyProfile:
    """A single Nash equilibrium strategy profile for a 2-player game.

    Args:
        row_strategy: Probability distribution over row player's actions.
        col_strategy: Probability distribution over column player's actions.
        row_payoff: Expected payoff for the row player under this profile.
        col_payoff: Expected payoff for the column player under this profile.
        is_pure: Whether both strategies are pure (single action with prob 1).
    """

    row_strategy: npt.NDArray[np.float64]
    col_strategy: npt.NDArray[np.float64]
    row_payoff: float
    col_payoff: float
    is_pure: bool


def _contains_boolean_value(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            return True
        if value.dtype == object:
            return any(_contains_boolean_value(item) for item in value.flat)
        return False
    if isinstance(value, (list, tuple)):
        return any(_contains_boolean_value(item) for item in value)
    return False


@dataclass(frozen=True)
class GameTheoryConfig:
    """Configuration for a Nash equilibrium computation.

    Args:
        payoff_matrix_row: Payoff matrix for the row player (shape m×n).
        payoff_matrix_col: Payoff matrix for the column player (shape m×n).
        atol: Absolute tolerance for floating-point comparisons.
        max_pure_probability: Threshold for classifying a strategy as pure.

    Raises:
        ValueError: If payoff matrices have invalid shapes or content.
    """

    payoff_matrix_row: npt.NDArray[np.float64]
    payoff_matrix_col: npt.NDArray[np.float64]
    atol: float = _DEFAULT_ATOL
    max_pure_probability: float = _DEFAULT_MAX_PURE_PROB

    def __post_init__(self) -> None:
        row_shape = np.asarray(self.payoff_matrix_row).shape
        col_shape = np.asarray(self.payoff_matrix_col).shape
        if len(row_shape) != 2 or len(col_shape) != 2:
            raise ValueError("Payoff matrices must be 2-dimensional")
        if row_shape != col_shape:
            raise ValueError(
                f"Payoff matrices must have equal shapes, got row={row_shape} and col={col_shape}"
            )
        if row_shape[0] < 1 or row_shape[1] < 1:
            raise ValueError(
                f"Payoff matrices must have at least 1 row and 1 column, got {row_shape}"
            )
        if _contains_boolean_value(self.payoff_matrix_row) or _contains_boolean_value(
            self.payoff_matrix_col
        ):
            raise ValueError("Payoff matrices must not contain boolean values")
        row_values = np.asarray(self.payoff_matrix_row, dtype=np.float64)
        col_values = np.asarray(self.payoff_matrix_col, dtype=np.float64)
        if not np.all(np.isfinite(row_values)) or not np.all(np.isfinite(col_values)):
            raise ValueError("Payoff matrices must contain only finite values")
        if not (0.0 <= float(self.max_pure_probability) <= 1.0):
            raise ValueError("max_pure_probability must be in [0.0, 1.0]")
        if not np.isfinite(float(self.atol)) or float(self.atol) <= 0.0:
            raise ValueError("atol must be positive and finite")


@dataclass(frozen=True)
class GameTheoryResult:
    """Nash equilibria found for a 2-player normal-form game."""

    config: GameTheoryConfig
    equilibria: tuple[StrategyProfile, ...]
    using_nashpy: bool

    @property
    def equilibrium_count(self) -> int:
        """Return the number of equilibria found."""
        return len(self.equilibria)

    @property
    def pure_equilibria(self) -> int:
        """Return the count of pure-strategy equilibria."""
        return sum(1 for e in self.equilibria if e.is_pure)

    @property
    def has_mixed(self) -> bool:
        """Return True if at least one mixed-strategy equilibrium exists."""
        return any(not e.is_pure for e in self.equilibria)

    def to_record(self) -> dict[str, Any]:
        """Serialize the result for API responses."""
        return {
            "row_strategies": [_round_array(eq.row_strategy) for eq in self.equilibria],
            "col_strategies": [_round_array(eq.col_strategy) for eq in self.equilibria],
            "row_payoffs": [round(eq.row_payoff, 10) for eq in self.equilibria],
            "col_payoffs": [round(eq.col_payoff, 10) for eq in self.equilibria],
            "is_pure": [eq.is_pure for eq in self.equilibria],
            "equilibrium_count": self.equilibrium_count,
            "pure_equilibria": self.pure_equilibria,
            "has_mixed": self.has_mixed,
            "num_row_strategies": int(self.config.payoff_matrix_row.shape[0]),
            "num_col_strategies": int(self.config.payoff_matrix_row.shape[1]),
            "using_nashpy": self.using_nashpy,
            "external_services_used": False,
        }


def run_game_theory(
    payoff_matrix_row: npt.ArrayLike,
    payoff_matrix_col: npt.ArrayLike,
    *,
    atol: float = _DEFAULT_ATOL,
    max_pure_probability: float = _DEFAULT_MAX_PURE_PROB,
) -> GameTheoryResult:
    """Compute all Nash equilibria for a 2-player normal-form game.

    Args:
        payoff_matrix_row: Payoff matrix for the row player (shape m×n).
        payoff_matrix_col: Payoff matrix for the column player (shape m×n).
        atol: Absolute tolerance for floating-point comparisons.
        max_pure_probability: Threshold for classifying a strategy as pure.

    Returns:
        Result containing all identified Nash equilibria.
    """
    if _contains_boolean_value(payoff_matrix_row) or _contains_boolean_value(payoff_matrix_col):
        raise ValueError("Payoff matrices must not contain boolean values")
    row = np.asarray(payoff_matrix_row, dtype=np.float64)
    col = np.asarray(payoff_matrix_col, dtype=np.float64)
    config = GameTheoryConfig(
        payoff_matrix_row=row,
        payoff_matrix_col=col,
        atol=atol,
        max_pure_probability=max_pure_probability,
    )

    if _NASHPY_AVAILABLE:
        try:
            equilibria = _solve_with_nashpy(row, col, config)
            return GameTheoryResult(
                config=config,
                equilibria=tuple(equilibria),
                using_nashpy=True,
            )
        except Exception:
            logger.warning("nashpy solver failed, falling back to support enumeration")

    equilibria = _solve_support_enumeration(row, col, config)
    return GameTheoryResult(
        config=config,
        equilibria=tuple(equilibria),
        using_nashpy=False,
    )


def _solve_with_nashpy(
    row: npt.NDArray[np.float64],
    col: npt.NDArray[np.float64],
    config: GameTheoryConfig,
) -> list[StrategyProfile]:
    """Compute Nash equilibria using nashpy."""
    import nashpy as nash  # type: ignore[import-untyped]

    game = nash.Game(row, col)
    equilibria_generator = game.support_enumeration()
    results: list[StrategyProfile] = []
    for sigma_row, sigma_col in equilibria_generator:
        sigma_row_np = np.asarray(sigma_row, dtype=np.float64)
        sigma_col_np = np.asarray(sigma_col, dtype=np.float64)
        row_payoff = float(sigma_row_np @ row @ sigma_col_np)
        col_payoff = float(sigma_row_np @ col @ sigma_col_np)
        results.append(
            StrategyProfile(
                row_strategy=sigma_row_np,
                col_strategy=sigma_col_np,
                row_payoff=row_payoff,
                col_payoff=col_payoff,
                is_pure=_is_pure_profile(sigma_row_np, sigma_col_np, config),
            )
        )
    return results


def _solve_support_enumeration(
    row: npt.NDArray[np.float64],
    col: npt.NDArray[np.float64],
    config: GameTheoryConfig,
) -> list[StrategyProfile]:
    """Compute all Nash equilibria via support enumeration.

    Enumerates all subsets of strategies for both players and solves the
    indifference equations for each support pair.
    """
    m, n = row.shape
    row_actions = list(range(m))
    col_actions = list(range(n))
    found: list[StrategyProfile] = []

    # Also check corner case: 1 strategy each
    if m == 1 and n == 1:
        sigma_row = np.ones(1, dtype=np.float64)
        sigma_col = np.ones(1, dtype=np.float64)
        row_payoff = float(row[0, 0])
        col_payoff = float(col[0, 0])
        found.append(
            StrategyProfile(
                row_strategy=sigma_row,
                col_strategy=sigma_col,
                row_payoff=row_payoff,
                col_payoff=col_payoff,
                is_pure=True,
            )
        )
        return found

    # Enumerate supports for player 1 (row)
    for k in range(1, m + 1):
        for support1 in combinations(row_actions, k):
            s1 = list(support1)
            # Enumerate supports for player 2 (col)
            for l_val in range(1, n + 1):
                for support2 in combinations(col_actions, l_val):
                    s2 = list(support2)

                    profile = _solve_support_pair(row, col, s1, s2, config)
                    if profile is not None:
                        # Check if this equilibrium is a duplicate
                        if not _is_duplicate(profile, found, config):
                            found.append(profile)

    # Sort: pure first, then mixed
    found.sort(key=lambda p: (not p.is_pure, list(p.row_strategy)))
    return found


def _solve_support_pair(
    row: npt.NDArray[np.float64],
    col: npt.NDArray[np.float64],
    support1: list[int],
    support2: list[int],
    config: GameTheoryConfig,
) -> StrategyProfile | None:
    """Solve for a Nash equilibrium on the given support pair.

    Returns None if no valid equilibrium exists on these supports.
    """
    m, n = row.shape
    _ = len(support1), len(support2)

    # Compute mixed strategy for player 1 (row) over support1 that makes
    # column player indifferent between actions in support2
    sigma1 = _solve_mixed_strategy(col, support2, support1, config.atol)
    if sigma1 is None:
        return None

    # Compute mixed strategy for player 2 (col) over support2 that makes
    # row player indifferent between actions in support1
    sigma2 = _solve_mixed_strategy(row.T, support1, support2, config.atol)
    if sigma2 is None:
        return None

    # Verify the equilibrium condition: no player benefits from deviating
    if not _is_nash_equilibrium(row, col, sigma1, sigma2, support1, support2, config):
        return None

    # Expand to full strategy space
    full_sigma1 = np.zeros(m, dtype=np.float64)
    for idx, prob in zip(support1, sigma1.tolist(), strict=True):
        full_sigma1[idx] = prob

    full_sigma2 = np.zeros(n, dtype=np.float64)
    for idx, prob in zip(support2, sigma2.tolist(), strict=True):
        full_sigma2[idx] = prob

    row_payoff = float(full_sigma1 @ row @ full_sigma2)
    col_payoff = float(full_sigma1 @ col @ full_sigma2)

    return StrategyProfile(
        row_strategy=full_sigma1,
        col_strategy=full_sigma2,
        row_payoff=row_payoff,
        col_payoff=col_payoff,
        is_pure=_is_pure_profile(full_sigma1, full_sigma2, config),
    )


def _solve_mixed_strategy(
    payoff: npt.NDArray[np.float64],
    opponent_support: list[int],
    own_support: list[int],
    atol: float,
) -> npt.NDArray[np.float64] | None:
    """Solve for the mixed strategy over own_support that makes opponent
    indifferent between all actions in opponent_support.

    Args:
        payoff: The opponent's payoff matrix (or its transpose) - when solving
            for player 1's mixed strategy, pass col (player 2's payoff).
        opponent_support: The support of the player we want to make indifferent.
        own_support: The support of the player whose mixed strategy we solve for.
        atol: Absolute tolerance.

    Returns:
        Mixed strategy probabilities over own_support, or None if unsolvable.
    """
    k = len(own_support)
    l_val = len(opponent_support)

    if k == 1:
        # Only one action in support, probability is 1.0
        return np.array([1.0], dtype=np.float64)

    # Build indifference equations: for each opponent action j != first,
    #   sum_i sigma[i] * payoff[i, j] = sum_i sigma[i] * payoff[i, first]
    # => sum_i sigma[i] * (payoff[i, j] - payoff[i, first]) = 0
    first_opp = opponent_support[0]
    num_eqs = l_val - 1
    a_eq = np.zeros((num_eqs, k), dtype=np.float64)

    for eq_idx, opp_action in enumerate(opponent_support[1:]):
        for i_idx, own_action in enumerate(own_support):
            a_eq[eq_idx, i_idx] = payoff[own_action, opp_action] - payoff[own_action, first_opp]

    # Add sum-to-1 constraint
    full_a = np.zeros((num_eqs + 1, k), dtype=np.float64)
    full_a[:num_eqs, :] = a_eq
    full_a[num_eqs, :] = 1.0

    full_b = np.zeros(num_eqs + 1, dtype=np.float64)
    full_b[num_eqs] = 1.0

    # Solve linear system
    try:
        if num_eqs + 1 == k:
            solution = np.linalg.solve(full_a, full_b)
        else:
            solution, *_rest = np.linalg.lstsq(full_a, full_b, rcond=None)
    except np.linalg.LinAlgError:
        return None

    # Check constraints: all probabilities >= -atol, sum ~= 1
    solution = np.asarray(solution, dtype=np.float64).flatten()
    if np.any(solution < -atol):
        return None
    if abs(float(np.sum(solution)) - 1.0) > atol * 10:
        return None

    # Normalize to ensure sum = 1 and clip near-zero values
    solution = np.clip(solution, 0.0, None)
    total = float(np.sum(solution))
    if total > 0:
        solution = solution / total
    else:
        return None

    return np.asarray(solution, dtype=np.float64)


def _is_nash_equilibrium(
    row: npt.NDArray[np.float64],
    col: npt.NDArray[np.float64],
    sigma1: npt.NDArray[np.float64],
    sigma2: npt.NDArray[np.float64],
    support1: list[int],
    support2: list[int],
    config: GameTheoryConfig,
) -> bool:
    """Verify that (sigma1, sigma2) is a Nash equilibrium.

    Check that no player can improve their payoff by deviating to a strategy
    outside their support.
    """
    m, n = row.shape
    atol = config.atol

    # Equilibrium payoffs
    full_sigma1 = np.zeros(m, dtype=np.float64)
    for idx, prob in zip(support1, sigma1.tolist(), strict=True):
        full_sigma1[idx] = prob

    full_sigma2 = np.zeros(n, dtype=np.float64)
    for idx, prob in zip(support2, sigma2.tolist(), strict=True):
        full_sigma2[idx] = prob

    eq_row_payoff = float(full_sigma1 @ row @ full_sigma2)
    eq_col_payoff = float(full_sigma1 @ col @ full_sigma2)

    # Row player: no action (in or out of support) should yield strictly higher payoff
    for i in range(m):
        dev_payoff = float(row[i, :] @ full_sigma2)
        if dev_payoff > eq_row_payoff + atol:
            return False

    # Column player: no action (in or out of support) should yield strictly higher payoff
    for j in range(n):
        dev_payoff = float(full_sigma1 @ col[:, j])
        if dev_payoff > eq_col_payoff + atol:
            return False

    return True


def _is_pure_profile(
    row_strategy: npt.NDArray[np.float64],
    col_strategy: npt.NDArray[np.float64],
    config: GameTheoryConfig,
) -> bool:
    """Check if a strategy profile is pure (single action per player)."""
    threshold = config.max_pure_probability
    row_max = float(np.max(row_strategy))
    col_max = float(np.max(col_strategy))
    return row_max >= threshold and col_max >= threshold


def _is_duplicate(
    profile: StrategyProfile,
    existing: list[StrategyProfile],
    config: GameTheoryConfig,
) -> bool:
    """Check if profile is a duplicate of an already-found equilibrium."""
    for eq in existing:
        if np.allclose(profile.row_strategy, eq.row_strategy, atol=config.atol) and np.allclose(
            profile.col_strategy, eq.col_strategy, atol=config.atol
        ):
            return True
    return False


def _round_array(arr: npt.NDArray[np.float64]) -> list[float]:
    """Round array values for JSON serialization."""
    return [round(float(x), 10) for x in arr.tolist()]


class NashEquilibrium:
    """Compatibility facade for deterministic two-player Nash analysis."""

    def __init__(
        self,
        payoff_matrix_row: npt.ArrayLike,
        payoff_matrix_col: npt.ArrayLike,
        *,
        enabled: bool = True,
    ) -> None:
        self.row = np.asarray(payoff_matrix_row, dtype=np.float64)
        self.col = np.asarray(payoff_matrix_col, dtype=np.float64)
        self.enabled = enabled

    def compute_mixed_equilibria(self) -> dict[str, Any]:
        if not self.enabled:
            return self._degraded()
        result = run_game_theory(self.row, self.col)
        record = result.to_record()
        record["model"] = "mixed_nash_equilibria"
        return record

    def pure_equilibria(self) -> dict[str, Any]:
        if not self.enabled:
            return self._degraded()
        equilibria: list[dict[str, float | int]] = []
        rows, cols = self.row.shape
        for row_action in range(rows):
            for col_action in range(cols):
                row_payoff = self.row[row_action, col_action]
                col_payoff = self.col[row_action, col_action]
                if (
                    row_payoff >= float(np.max(self.row[:, col_action])) - _DEFAULT_ATOL
                    and col_payoff >= float(np.max(self.col[row_action, :])) - _DEFAULT_ATOL
                ):
                    equilibria.append(
                        {
                            "row_action": row_action,
                            "col_action": col_action,
                            "row_payoff": round(float(row_payoff), 10),
                            "col_payoff": round(float(col_payoff), 10),
                        }
                    )
        return {
            "model": "pure_nash_equilibria",
            "pure_equilibria": equilibria,
            "pure_equilibria_count": len(equilibria),
            "external_services_used": False,
        }

    def best_response_analysis(self) -> dict[str, Any]:
        if not self.enabled:
            return self._degraded()
        row_best = {
            str(col_action): np.flatnonzero(
                np.isclose(self.row[:, col_action], np.max(self.row[:, col_action]))
            )
            .astype(int)
            .tolist()
            for col_action in range(self.row.shape[1])
        }
        col_best = {
            str(row_action): np.flatnonzero(
                np.isclose(self.col[row_action, :], np.max(self.col[row_action, :]))
            )
            .astype(int)
            .tolist()
            for row_action in range(self.row.shape[0])
        }
        return {
            "model": "best_response_analysis",
            "row_best_responses": row_best,
            "col_best_responses": col_best,
            "external_services_used": False,
        }

    def to_record(self) -> dict[str, Any]:
        if not self.enabled:
            return self._degraded()
        return {
            "model": "enhanced_nash_equilibrium",
            "equilibria": self.compute_mixed_equilibria(),
            "pure_equilibria_analysis": self.pure_equilibria(),
            "best_response_analysis": self.best_response_analysis(),
            "external_services_used": False,
        }

    @staticmethod
    def _degraded() -> dict[str, Any]:
        return {"status": "degraded", "empty": True, "external_services_used": False}
