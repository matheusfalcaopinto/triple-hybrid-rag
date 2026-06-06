from pathlib import Path

LEDGER_PATH = Path(__file__).resolve().parents[1] / "docs" / "ARCHITECTURE_DECISION_LEDGER.md"

REQUIRED_HEADINGS = [
    "# Architecture Decision Ledger",
    "## Fixed Decisions",
    "## Reference Defaults",
    "## User-Decision Triggers",
    "## Provider Posture",
    "## Compatibility Policy",
    "## Migration Policy",
    "## Behavior-Only Ouroboros Reconstruction",
    "## Feature Flag and Evaluation Gates",
]


def _ledger_text() -> str:
    return LEDGER_PATH.read_text(encoding="utf-8")


def test_required_headings_are_declared() -> None:
    text = _ledger_text()

    for heading in REQUIRED_HEADINGS:
        assert heading in text


def test_fixed_decisions_and_reference_defaults_are_declared() -> None:
    text = _ledger_text()

    assert "Triple-Hybrid RAG remains a modular retrieval platform" in text
    assert "lexical, semantic, and graph retrieval" in text
    assert "PostgreSQL plus pgvector" in text
    assert "Use `RAGConfig`" in text
    assert "Advanced capabilities stay behind feature flags and evaluation gates" in text


def test_user_decision_triggers_are_declared() -> None:
    text = _ledger_text()

    required_triggers = [
        "License risk",
        "External sensitive provider use",
        "Destructive migrations",
        "Tenant/provenance adapter failure",
        "Latency/cost/security conflicts",
        "Incompatible research-derived invariants",
    ]

    for trigger in required_triggers:
        assert trigger in text


def test_ouroboros_no_copy_policy_required() -> None:
    text = _ledger_text()

    assert "Ouroboros source code must not be copied" in text
    assert "unless license/provenance is explicitly approved" in text
    assert "Only behavior-level reconstruction is permitted" in text
    assert "direct source copying" in text
    assert "line-by-line translation" in text


def test_provider_posture_and_compatibility_policy_are_declared() -> None:
    text = _ledger_text()

    assert "pluggable hybrid providers" in text
    assert "External/commercial providers are optional and disabled unless configured" in text
    assert "Sensitive collections default local/no-network unless explicitly configured" in text
    assert "`thr` and `thr-dashboard` entrypoints are preserved" in text
    assert "documented migration shim replaces them" in text


def test_migration_policy_requires_evidence_and_gates() -> None:
    text = _ledger_text()

    assert "contract-first and evidence-backed" in text
    assert "Prefer additive schema changes" in text
    assert "Record command output or test evidence" in text
    assert "`.sisyphus/evidence/`" in text
    assert (
        "Do not enable migrated behavior by default until tests and evaluation gates pass" in text
    )
