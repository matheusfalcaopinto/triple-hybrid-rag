from __future__ import annotations

from typing import Any, cast

import pytest

from triple_hybrid_rag.agents.budget_enforcer import BudgetEnforcer
from triple_hybrid_rag.config import RAGConfig


def enforcer(**overrides: Any) -> BudgetEnforcer:
    return BudgetEnforcer(
        cast(Any, RAGConfig)(
            _env_file=None,
            rag_config_toml_path="",
            rag_budget_enforcer_enabled=True,
            rag_budget_max_tokens_per_session=10,
            rag_budget_max_cost_per_session=1,
            **overrides,
        )
    )


@pytest.mark.parametrize(
    "tokens,cost",
    [(-1, 0), (True, 0), (1.2, 0), (1, -1), (1, float("nan")), (1, float("inf")), (1, True)],
)
def test_invalid_usage_cannot_refund_or_disable_a_budget(tokens: Any, cost: Any) -> None:
    budget = enforcer()
    budget.track_usage("session", 10, cost=1)
    with pytest.raises(ValueError):
        budget.track_usage("session", tokens, cost=cost)
    usage = budget.get_session_usage("session")
    assert usage is not None and usage.total_tokens == 10 and usage.total_cost == 1
    budget.track_usage("session", 1)
    assert not budget.check_budget("session")
    assert budget.check_budget("other-session")


@pytest.mark.parametrize("confidence", [-1, 2, float("nan"), float("inf"), True, "0.5"])
def test_invalid_confidence_cannot_route_a_review(confidence: Any) -> None:
    with pytest.raises(ValueError):
        enforcer().route_for_review(confidence)


def test_review_band_requires_ordered_thresholds() -> None:
    budget = enforcer(rag_auto_reject_threshold=0.9, rag_auto_approve_threshold=0.8)
    with pytest.raises(ValueError, match="threshold"):
        budget.route_for_review(0.85)
    assert enforcer().route_for_review(0.5).action == "HUMAN_REVIEW"
