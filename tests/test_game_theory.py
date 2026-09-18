from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
import pytest

from triple_hybrid_rag.analytics.game_theory import (
    GameTheoryConfig,
    StrategyProfile,
    run_game_theory,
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
    spec = importlib.util.spec_from_file_location("dashboard_game_theory_under_test", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ── Prisoner's Dilemma known case ──────────────────────────────────────

_PD_ROW = [[-1.0, -3.0], [0.0, -2.0]]
_PD_COL = [[-1.0, 0.0], [-3.0, -2.0]]


def test_prisoners_dilemma_returns_unique_defect_equilibrium() -> None:
    result = run_game_theory(_PD_ROW, _PD_COL)

    assert result.equilibrium_count == 1
    assert result.pure_equilibria == 1
    assert not result.has_mixed

    eq = result.equilibria[0]
    assert eq.is_pure
    np.testing.assert_allclose(eq.row_strategy, [0.0, 1.0], atol=1e-8)
    np.testing.assert_allclose(eq.col_strategy, [0.0, 1.0], atol=1e-8)
    assert eq.row_payoff == pytest.approx(-2.0)
    assert eq.col_payoff == pytest.approx(-2.0)


def test_prisoners_dilemma_to_record_shape() -> None:
    result = run_game_theory(_PD_ROW, _PD_COL)
    record = result.to_record()

    assert record["equilibrium_count"] == 1
    assert record["pure_equilibria"] == 1
    assert record["has_mixed"] is False
    assert record["external_services_used"] is False
    assert record["num_row_strategies"] == 2
    assert record["num_col_strategies"] == 2

    row_strategies = record["row_strategies"]
    assert len(row_strategies) == 1
    np.testing.assert_allclose(row_strategies[0], [0.0, 1.0], atol=1e-8)

    col_strategies = record["col_strategies"]
    np.testing.assert_allclose(col_strategies[0], [0.0, 1.0], atol=1e-8)


# ── Matching Pennies (mixed equilibrium) ───────────────────────────────

_MP_ROW = [[1.0, -1.0], [-1.0, 1.0]]
_MP_COL = [[-1.0, 1.0], [1.0, -1.0]]


def test_matching_pennies_returns_mixed_equilibrium() -> None:
    result = run_game_theory(_MP_ROW, _MP_COL)

    assert result.equilibrium_count == 1
    assert result.has_mixed
    assert result.pure_equilibria == 0

    eq = result.equilibria[0]
    assert not eq.is_pure
    np.testing.assert_allclose(eq.row_strategy, [0.5, 0.5], atol=1e-8)
    np.testing.assert_allclose(eq.col_strategy, [0.5, 0.5], atol=1e-8)
    assert eq.row_payoff == pytest.approx(0.0)
    assert eq.col_payoff == pytest.approx(0.0)


# ── Battle of the Sexes ────────────────────────────────────────────────

_BOS_ROW = [[3.0, 0.0], [0.0, 2.0]]
_BOS_COL = [[2.0, 0.0], [0.0, 3.0]]


def test_battle_of_sexes_returns_three_equilibria() -> None:
    result = run_game_theory(_BOS_ROW, _BOS_COL)

    assert result.equilibrium_count == 3
    assert result.pure_equilibria == 2
    assert result.has_mixed

    mixed_eqs = [e for e in result.equilibria if not e.is_pure]
    assert len(mixed_eqs) == 1
    mixed = mixed_eqs[0]
    np.testing.assert_allclose(mixed.row_strategy, [0.6, 0.4], atol=1e-6)
    np.testing.assert_allclose(mixed.col_strategy, [0.4, 0.6], atol=1e-6)

    pure_eqs = [e for e in result.equilibria if e.is_pure]
    assert len(pure_eqs) == 2


# ── Single action (1×1) edge case ──────────────────────────────────────

_SINGLE_ROW = [[5.0]]
_SINGLE_COL = [[3.0]]


def test_single_action_game_returns_trivial_equilibrium() -> None:
    result = run_game_theory(_SINGLE_ROW, _SINGLE_COL)

    assert result.equilibrium_count == 1
    eq = result.equilibria[0]
    assert eq.is_pure
    np.testing.assert_allclose(eq.row_strategy, [1.0], atol=1e-8)
    np.testing.assert_allclose(eq.col_strategy, [1.0], atol=1e-8)
    assert eq.row_payoff == pytest.approx(5.0)
    assert eq.col_payoff == pytest.approx(3.0)


# ── Deterministic reproducibility ──────────────────────────────────────


def test_same_matrices_produce_identical_results() -> None:
    first = run_game_theory(_MP_ROW, _MP_COL)
    second = run_game_theory(_MP_ROW, _MP_COL)

    assert first.equilibrium_count == second.equilibrium_count
    for eq1, eq2 in zip(first.equilibria, second.equilibria, strict=True):
        np.testing.assert_allclose(eq1.row_strategy, eq2.row_strategy, atol=1e-12)
        np.testing.assert_allclose(eq1.col_strategy, eq2.col_strategy, atol=1e-12)
        assert eq1.row_payoff == pytest.approx(eq2.row_payoff)
        assert eq1.col_payoff == pytest.approx(eq2.col_payoff)


# ── Config validation ──────────────────────────────────────────────────


def test_rejects_non_2d_payoff_matrix() -> None:
    with pytest.raises(ValueError, match="2-dimensional"):
        GameTheoryConfig(
            payoff_matrix_row=np.array([1, 2], dtype=np.float64),
            payoff_matrix_col=np.array([[1]], dtype=np.float64),
        )


def test_rejects_mismatched_payoff_shapes() -> None:
    with pytest.raises(ValueError, match="equal shapes"):
        GameTheoryConfig(
            payoff_matrix_row=np.array([[1, 2]], dtype=np.float64),
            payoff_matrix_col=np.array([[1]], dtype=np.float64),
        )


def test_rejects_empty_payoff_matrix() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        GameTheoryConfig(
            payoff_matrix_row=np.empty((0, 2), dtype=np.float64),
            payoff_matrix_col=np.empty((0, 2), dtype=np.float64),
        )


@pytest.mark.parametrize(
    ("row", "col"),
    [
        ([[float("nan")]], [[1.0]]),
        ([[float("inf")]], [[1.0]]),
        ([[1.0]], [[float("-inf")]]),
    ],
)
def test_rejects_non_finite_payoff_values(row: list[list[float]], col: list[list[float]]) -> None:
    with pytest.raises(ValueError, match="finite"):
        run_game_theory(row, col)


@pytest.mark.parametrize("atol", [float("nan"), float("inf"), float("-inf")])
def test_rejects_non_finite_tolerance(atol: float) -> None:
    with pytest.raises(ValueError, match="atol.*finite"):
        GameTheoryConfig(
            payoff_matrix_row=np.array([[1.0]]),
            payoff_matrix_col=np.array([[1.0]]),
            atol=atol,
        )


def test_rejects_invalid_pure_threshold() -> None:
    with pytest.raises(ValueError, match="max_pure_probability"):
        GameTheoryConfig(
            payoff_matrix_row=np.array([[1.0]], dtype=np.float64),
            payoff_matrix_col=np.array([[1.0]], dtype=np.float64),
            max_pure_probability=1.5,
        )


def test_rejects_negative_atol() -> None:
    with pytest.raises(ValueError, match="atol must be positive"):
        GameTheoryConfig(
            payoff_matrix_row=np.array([[1.0]], dtype=np.float64),
            payoff_matrix_col=np.array([[1.0]], dtype=np.float64),
            atol=0.0,
        )


# ── Mixed equilibrium payoff verification ──────────────────────────────


def test_mixed_equilibrium_payoffs_are_no_worse_than_pure_deviations() -> None:
    """Verify that in a mixed NE, playing the mixed strategy yields at least
    as much as any pure strategy deviation would."""
    result = run_game_theory(_BOS_ROW, _BOS_COL)
    mixed = [e for e in result.equilibria if not e.is_pure][0]

    row = np.asarray(_BOS_ROW, dtype=np.float64)
    col = np.asarray(_BOS_COL, dtype=np.float64)

    # Row player: mixed payoff vs each pure strategy payoff against col's mix
    eq_row = mixed.row_payoff
    for i in range(len(mixed.row_strategy)):
        pure_payoff = float(row[i, :] @ mixed.col_strategy)
        assert pure_payoff <= eq_row + 1e-8, f"Row action {i} yields {pure_payoff} > eq {eq_row}"

    # Column player similarly
    eq_col = mixed.col_payoff
    for j in range(len(mixed.col_strategy)):
        pure_payoff = float(mixed.row_strategy @ col[:, j])
        assert pure_payoff <= eq_col + 1e-8, f"Col action {j} yields {pure_payoff} > eq {eq_col}"


# ── 3×3 game (Rock-Paper-Scissors variant) ────────────────────────────


_RPS_ROW = [[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]]
_RPS_COL = [[0.0, 1.0, -1.0], [-1.0, 0.0, 1.0], [1.0, -1.0, 0.0]]


def test_rock_paper_scissors_mixed_equilibrium() -> None:
    result = run_game_theory(_RPS_ROW, _RPS_COL)

    # RPS has exactly one Nash equilibrium: both play uniformly random
    assert result.equilibrium_count >= 1
    mixed_eq = result.equilibria[0]
    np.testing.assert_allclose(mixed_eq.row_strategy, [1.0 / 3.0] * 3, atol=1e-4)
    np.testing.assert_allclose(mixed_eq.col_strategy, [1.0 / 3.0] * 3, atol=1e-4)
    assert mixed_eq.row_payoff == pytest.approx(0.0, abs=1e-4)


# ── StrategyProfile properties ─────────────────────────────────────────


def test_strategy_profile_pure_detection_with_custom_threshold() -> None:
    profile = StrategyProfile(
        row_strategy=np.array([0.99, 0.01], dtype=np.float64),
        col_strategy=np.array([0.01, 0.99], dtype=np.float64),
        row_payoff=1.0,
        col_payoff=2.0,
        is_pure=True,
    )
    assert profile.is_pure


def test_game_theory_result_properties() -> None:
    result = run_game_theory(_BOS_ROW, _BOS_COL)
    assert result.equilibrium_count == 3
    assert result.pure_equilibria == 2
    assert result.has_mixed


# ── Payoff correctness in to_record ────────────────────────────────────


def test_to_record_payoff_precision() -> None:
    result = run_game_theory(_PD_ROW, _PD_COL)
    record = result.to_record()

    assert record["row_payoffs"] == [-2.0]
    assert record["col_payoffs"] == [-2.0]
    assert isinstance(record["row_payoffs"][0], float)


# ── Dashboard endpoint integration ─────────────────────────────────────


def test_dashboard_game_theory_endpoint_returns_v1_json_shape() -> None:
    main = _load_dashboard_main()
    request = main.GameTheoryRequest(
        payoff_matrix_row=_PD_ROW,
        payoff_matrix_col=_PD_COL,
    )

    payload = asyncio.run(main.v1_game_theory(request))
    nash_record = payload["nash"]

    assert payload["api_version"] == "v1"
    assert nash_record["equilibrium_count"] == 1
    assert nash_record["pure_equilibria"] == 1
    assert nash_record["external_services_used"] is False
    assert len(nash_record["row_strategies"]) == 1
    assert len(nash_record["col_strategies"]) == 1
    np.testing.assert_allclose(nash_record["row_strategies"][0], [0.0, 1.0], atol=1e-8)
    np.testing.assert_allclose(nash_record["col_strategies"][0], [0.0, 1.0], atol=1e-8)


def test_dashboard_game_theory_endpoint_with_battle_of_sexes() -> None:
    main = _load_dashboard_main()
    request = main.GameTheoryRequest(
        payoff_matrix_row=_BOS_ROW,
        payoff_matrix_col=_BOS_COL,
    )

    payload = asyncio.run(main.v1_game_theory(request))
    nash_record = payload["nash"]

    assert payload["api_version"] == "v1"
    assert nash_record["equilibrium_count"] == 3
    assert nash_record["pure_equilibria"] == 2
    assert nash_record["has_mixed"] is True


def test_dashboard_game_theory_endpoint_rejects_invalid_input() -> None:
    from fastapi import HTTPException

    main = _load_dashboard_main()
    request = main.GameTheoryRequest(
        payoff_matrix_row=[[1, 2], [3, 4]],
        payoff_matrix_col=[[5]],
    )

    try:
        asyncio.run(main.v1_game_theory(request))
        pytest.fail("Expected 422 error")
    except HTTPException as exc:
        assert exc.status_code == 422
        detail: dict = cast(dict, exc.detail)
        assert detail.get("reason") == "invalid_game_theory_input"


@pytest.mark.parametrize("matrix", ([[True]], [[1.0, False]]))
def test_game_theory_rejects_boolean_payoff_values(matrix: list[list[object]]) -> None:
    with pytest.raises(ValueError, match="boolean"):
        run_game_theory(matrix, [[1.0 for _ in row] for row in matrix])
    with pytest.raises(ValueError, match="boolean"):
        GameTheoryConfig(
            payoff_matrix_row=matrix,
            payoff_matrix_col=[[1.0 for _ in row] for row in matrix],
        )
