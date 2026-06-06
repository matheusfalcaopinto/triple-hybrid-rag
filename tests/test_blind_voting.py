from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from triple_hybrid_rag.graph.voting import (
    BlindVoteBallot,
    BlindVotingConfig,
    BlindVotingProtocol,
    FactVoteOutcome,
    VoteChoice,
)

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "database" / "schema.sql"
NOW = datetime(2026, 5, 15, 12, 0, 0)


def _ballot(
    source_id: str,
    choice: VoteChoice,
    *,
    fact_id: str = "fact-52",
    fact_type: str = "supply_chain",
    submitted_at: datetime = NOW,
) -> BlindVoteBallot:
    return BlindVoteBallot(
        tenant_id="tenant-a",
        fact_id=fact_id,
        fact_type=fact_type,
        source_id=source_id,
        choice=choice,
        submitted_at=submitted_at,
        evidence_id=f"evidence-{source_id}",
        metadata={"source_kind": "test"},
    )


def test_blind_submission_returns_receipt_without_tally_or_other_votes() -> None:
    protocol = BlindVotingProtocol()

    first = protocol.cast_vote(_ballot("source-a", VoteChoice.SUPPORT))
    protocol.cast_vote(_ballot("source-b", VoteChoice.REJECT))

    assert first.fact_id == "fact-52"
    assert first.source_id == "source-a"
    assert not hasattr(first, "support_score")
    assert not hasattr(first, "reject_score")
    assert not hasattr(first, "ballot_count")
    assert "source-b" not in repr(first)


def test_weighted_supermajority_accepts_fact() -> None:
    protocol = BlindVotingProtocol(
        BlindVotingConfig(
            source_weights={"source-a": 3.0, "source-b": 1.0, "source-c": 1.0},
            supermajority_thresholds={"supply_chain": 0.70},
        )
    )
    protocol.cast_vote(_ballot("source-a", VoteChoice.SUPPORT))
    protocol.cast_vote(_ballot("source-b", VoteChoice.SUPPORT))
    protocol.cast_vote(_ballot("source-c", VoteChoice.REJECT))

    result = protocol.tally_fact(
        tenant_id="tenant-a",
        fact_id="fact-52",
        fact_type="supply_chain",
        tally_timestamp=NOW,
    )

    assert result.outcome is FactVoteOutcome.ACCEPTED
    assert result.support_score == pytest.approx(4.0)
    assert result.reject_score == pytest.approx(1.0)
    assert result.support_ratio == pytest.approx(0.8)
    assert result.threshold == pytest.approx(0.70)


def test_insufficient_supermajority_is_contested() -> None:
    protocol = BlindVotingProtocol(
        BlindVotingConfig(source_weights={"source-a": 1.0, "source-b": 1.0})
    )
    protocol.cast_vote(_ballot("source-a", VoteChoice.SUPPORT))
    protocol.cast_vote(_ballot("source-b", VoteChoice.REJECT))

    result = protocol.tally_fact(
        tenant_id="tenant-a",
        fact_id="fact-52",
        fact_type="supply_chain",
        tally_timestamp=NOW,
    )

    assert result.outcome is FactVoteOutcome.CONTESTED
    assert result.claim_chain_records[0]["status_effect"] == "disputed"
    assert result.claim_chain_records[0]["link_type"] == "contradicts"


def test_reject_supermajority_rejects_fact() -> None:
    protocol = BlindVotingProtocol(
        BlindVotingConfig(source_weights={"source-a": 4.0, "source-b": 1.0})
    )
    protocol.cast_vote(_ballot("source-a", VoteChoice.REJECT))
    protocol.cast_vote(_ballot("source-b", VoteChoice.SUPPORT))

    result = protocol.tally_fact(
        tenant_id="tenant-a",
        fact_id="fact-52",
        fact_type="supply_chain",
        tally_timestamp=NOW,
    )

    assert result.outcome is FactVoteOutcome.REJECTED
    assert result.reject_ratio == pytest.approx(0.8)
    assert result.claim_chain_records[0]["status_effect"] == "invalidated"


def test_per_fact_threshold_override_changes_outcome() -> None:
    protocol = BlindVotingProtocol(
        BlindVotingConfig(
            source_weights={"source-a": 2.0, "source-b": 1.0},
            default_supermajority_threshold=0.75,
            supermajority_thresholds={"low_risk": 0.60},
        )
    )
    protocol.cast_vote(_ballot("source-a", VoteChoice.SUPPORT, fact_type="low_risk"))
    protocol.cast_vote(_ballot("source-b", VoteChoice.REJECT, fact_type="low_risk"))

    default_result = protocol.tally_fact(
        tenant_id="tenant-a",
        fact_id="fact-52",
        fact_type="supply_chain",
        tally_timestamp=NOW,
    )
    override_result = protocol.tally_fact(
        tenant_id="tenant-a",
        fact_id="fact-52",
        fact_type="low_risk",
        tally_timestamp=NOW,
    )

    assert default_result.outcome is FactVoteOutcome.CONTESTED
    assert override_result.outcome is FactVoteOutcome.ACCEPTED
    assert override_result.threshold == pytest.approx(0.60)


def test_time_decay_weights_recent_votes_more_than_stale_votes() -> None:
    protocol = BlindVotingProtocol(
        BlindVotingConfig(
            source_weights={"fresh-source": 1.0, "stale-source": 1.0},
            evidence_half_life=timedelta(days=1),
        )
    )
    protocol.cast_vote(
        _ballot(
            "fresh-source",
            VoteChoice.SUPPORT,
            submitted_at=NOW - timedelta(hours=1),
        )
    )
    protocol.cast_vote(
        _ballot(
            "stale-source",
            VoteChoice.REJECT,
            submitted_at=NOW - timedelta(days=5),
        )
    )

    result = protocol.tally_fact(
        tenant_id="tenant-a",
        fact_id="fact-52",
        fact_type="supply_chain",
        tally_timestamp=NOW,
    )

    assert result.outcome is FactVoteOutcome.ACCEPTED
    assert result.support_score > result.reject_score
    assert result.reject_score == pytest.approx(0.03125)


def test_audit_trail_records_submission_and_tally_deterministically() -> None:
    protocol = BlindVotingProtocol()
    receipt = protocol.cast_vote(_ballot("source-a", VoteChoice.SUPPORT))
    result = protocol.tally_fact(
        tenant_id="tenant-a",
        fact_id="fact-52",
        fact_type="supply_chain",
        tally_timestamp=NOW,
    )

    audit = protocol.audit_trail(tenant_id="tenant-a", fact_id="fact-52")

    assert [record.action for record in audit] == ["ballot_submitted", "fact_tallied"]
    assert audit[0].event_id == receipt.audit_event_id
    assert audit[1].event_id == result.audit_event_id
    assert audit[1].outcome == "accepted"


def test_claim_chain_compatible_metadata_for_contested_fact() -> None:
    protocol = BlindVotingProtocol()
    protocol.cast_vote(_ballot("source-a", VoteChoice.SUPPORT))
    protocol.cast_vote(_ballot("source-b", VoteChoice.REJECT))

    result = protocol.tally_fact(
        tenant_id="tenant-a",
        fact_id="fact-52",
        fact_type="supply_chain",
        tally_timestamp=NOW,
    )
    record = result.claim_chain_records[0]

    assert record["tenant_id"] == "tenant-a"
    assert record["owner_type"] == "candidate_fact"
    assert record["owner_id"] == "fact-52"
    assert record["source_type"] == "blind_vote_tally"
    assert record["source_event_id"] == result.audit_event_id
    assert record["status_effect"] == "disputed"
    assert record["metadata"] == {
        "fact_id": "fact-52",
        "fact_type": "supply_chain",
        "outcome": "contested",
        "tallied_at": NOW.isoformat(),
    }


def test_config_validation_rejects_unsafe_thresholds_and_weights() -> None:
    with pytest.raises(ValueError, match="default_supermajority_threshold"):
        BlindVotingConfig(default_supermajority_threshold=0.5)
    with pytest.raises(ValueError, match="source_weights"):
        BlindVotingConfig(source_weights={"source-a": 0.0})
    with pytest.raises(ValueError, match="evidence_half_life"):
        BlindVotingConfig(evidence_half_life=timedelta(seconds=0))


def test_schema_adds_idempotent_tenant_scoped_blind_voting_tables() -> None:
    schema = SCHEMA_PATH.read_text(encoding="utf-8")

    for table_name in (
        "rag_blind_vote_ballots",
        "rag_blind_vote_tallies",
        "rag_blind_vote_audit_events",
    ):
        assert f"CREATE TABLE IF NOT EXISTS {table_name}" in schema
        assert f"ALTER TABLE {table_name} ENABLE ROW LEVEL SECURITY;" in schema
        assert f"ALTER TABLE {table_name} FORCE ROW LEVEL SECURITY;" in schema
        assert f"{table_name}_tenant_isolation" in schema
        assert _table_definition(schema, table_name).count("tenant_id TEXT NOT NULL") == 1

    assert "CREATE INDEX IF NOT EXISTS rag_blind_vote_ballots_fact_idx" in schema
    assert "CREATE INDEX IF NOT EXISTS rag_blind_vote_tallies_fact_idx" in schema
    assert "CREATE INDEX IF NOT EXISTS rag_blind_vote_audit_fact_idx" in schema
    assert "claim_chain_metadata JSONB" in schema
    assert "CREATE POLICY rag_blind_vote_ballots_tenant_isolation" in schema


def _table_definition(schema: str, table_name: str) -> str:
    start_token = f"CREATE TABLE IF NOT EXISTS {table_name} ("
    start = schema.find(start_token)
    assert start >= 0, table_name
    end = schema.find("\n);", start)
    assert end >= 0, table_name
    return schema[start : end + len("\n);")]
