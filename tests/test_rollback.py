"""Tests for disable-only feature rollback contracts."""

from __future__ import annotations

import json

import pytest

from triple_hybrid_rag import cli
from triple_hybrid_rag.capabilities import GateStatus
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.rollback import RollbackManager, RollbackRejectedError


def test_snapshot_captures_feature_state_and_lifecycle() -> None:
    manager = RollbackManager(
        RAGConfig(rag_hyde_enabled=True),
        eval_gate_status={"eval.hyde.retrieval_quality": GateStatus.PASSING},
    )

    snapshot = manager.get_rollback_snapshot()

    assert snapshot["hyde"].config_flag == "rag_hyde_enabled"
    assert snapshot["hyde"].requested_enabled is True
    assert snapshot["hyde"].effective_enabled is True
    assert snapshot["hyde"].reason == "enabled"
    assert snapshot["hyde"].lifecycle_state == "implemented_gated"
    assert snapshot["hyde"].rollback_state == "implemented_disabled"


def test_rollback_disables_hyde_and_tracks_implemented_disabled_state() -> None:
    manager = RollbackManager(
        RAGConfig(rag_hyde_enabled=True),
        eval_gate_status={"eval.hyde.retrieval_quality": "passing"},
    )

    result = manager.rollback_feature("hyde")

    assert result.config_overrides == {"rag_hyde_enabled": False}
    assert result.before.effective_enabled is True
    assert result.after.requested_enabled is False
    assert result.after.effective_enabled is False
    assert result.after.reason == "flag_disabled"
    assert result.effective_lifecycle_state == "implemented_disabled"
    assert result.baseline_safety.safe is True
    assert result.baseline_safety.disabled_flags == ()
    assert manager.rolled_back_features()["hyde"] == result


def test_baseline_retrieval_verification_reports_disabled_required_channel() -> None:
    manager = RollbackManager(RAGConfig(rag_semantic_enabled=False))

    report = manager.verify_baseline_retrieval()

    assert report.safe is False
    assert report.enabled_flags == ("rag_lexical_enabled", "rag_graph_enabled")
    assert report.disabled_flags == ("rag_semantic_enabled",)


def test_verify_rollback_safe_checks_baseline_after_feature_disable() -> None:
    manager = RollbackManager(RAGConfig(rag_hyde_enabled=True))

    report = manager.verify_rollback_safe("hyde")

    assert report.safe is True
    assert report.disabled_flags == ()


def test_required_postgres_vector_rollback_is_rejected() -> None:
    manager = RollbackManager(RAGConfig())

    with pytest.raises(RollbackRejectedError, match="required baseline feature"):
        manager.rollback_feature("postgres_vector")


def test_rollback_rejects_when_baseline_retrieval_is_unsafe() -> None:
    manager = RollbackManager(
        RAGConfig(rag_hyde_enabled=True, rag_graph_enabled=False),
        eval_gate_status={"eval.hyde.retrieval_quality": "passing"},
    )

    with pytest.raises(RollbackRejectedError, match="baseline retrieval unsafe"):
        manager.rollback_feature("hyde")


def test_rollback_cli_parses_and_emits_json(capsys: pytest.CaptureFixture[str]) -> None:
    args = cli._build_parser().parse_args(["rollback", "hyde", "--json"])

    cli._run_rollback(args)

    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "rollback"
    assert payload["status"] == "pass"
    assert payload["feature_id"] == "hyde"
    assert payload["config_overrides"] == {"rag_hyde_enabled": False}
    assert payload["effective_lifecycle_state"] == "implemented_disabled"
    assert payload["baseline_safety"]["safe"] is True


def test_rollback_cli_rejects_required_feature(capsys: pytest.CaptureFixture[str]) -> None:
    args = cli._build_parser().parse_args(["rollback", "postgres_vector", "--json"])

    with pytest.raises(SystemExit) as exc_info:
        cli._run_rollback(args)

    payload = json.loads(capsys.readouterr().out)
    assert exc_info.value.code == 2
    assert payload["status"] == "rejected"
    assert payload["feature_id"] == "postgres_vector"
    assert "required baseline feature" in payload["message"]
