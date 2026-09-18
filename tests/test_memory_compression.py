from __future__ import annotations

from datetime import datetime, timedelta

from triple_hybrid_rag.capabilities import (
    CAPABILITY_REGISTRY,
    CapabilityLifecycle,
    GateStatus,
    resolve_capability,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import MemoryRecord, MemoryScope, MemoryStatus
from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding
from triple_hybrid_rag.memory_compression import MemoryCompressor

NOW = datetime(2026, 5, 15, 12, 0, 0)


def _gate_binding(capability_id: str = "default") -> EvalGateBinding:
    _ = capability_id
    return EvalGateBinding(
        tenant_id="default",
        config_fingerprint="config:test",
        model_fingerprint="model:test",
        corpus_fingerprint="corpus:test",
        schema_revision="schema:test",
        code_revision="code:test",
    )


def _passing_memory_compression_gate() -> dict[str, dict[str, object]]:
    return {
        "eval.research.memory_compression.memory_quality": {
            "status": GateStatus.PASSING.value,
            "metrics": {
                "ndcg@5": 1.0,
                "mrr": 1.0,
                "recall@10": 1.0,
                "p95_latency_ms": 1.0,
                "provider_calls": 0,
                "pass": True,
            },
            "metadata": {
                "tenant_id": "default",
                "capability_id": "research.memory_compression",
                "config_fingerprint": "config:test",
                "model_fingerprint": "model:test",
                "corpus_fingerprint": "corpus:test",
                "schema_revision": "schema:test",
                "code_revision": "code:test",
                "required_metrics": ["ndcg", "mrr", "recall"],
                "threshold_version": "retrieval_quality.v1",
                "metric_thresholds": {"min_ndcg": 1.0, "min_mrr": 1.0, "min_recall": 1.0},
                "pass_explicit": True,
                "validation_tier": "candidate_runtime_real_provider",
                "real_provider_validation": True,
                "promotion_eligible": True,
                "controlled_degradation_detected": True,
                "feature_exercised": True,
            },
        }
    }


def _memory(
    memory_id: str,
    tenant_id: str,
    subject_id: str,
    text: str,
    *,
    created_at: datetime | None = None,
    scope: MemoryScope = MemoryScope.USER,
    fact_key: str = "project.alpha",
    fact_value: str | None = None,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    expires_at: datetime | None = None,
) -> MemoryRecord:
    timestamp = created_at or NOW
    return MemoryRecord(
        memory_id=memory_id,
        tenant_id=tenant_id,
        subject_id=subject_id,
        scope=scope,
        status=status,
        text=text,
        fact_key=fact_key,
        fact_value=fact_value or text,
        created_at=timestamp,
        updated_at=timestamp,
        expires_at=expires_at,
        metadata={"keywords": ["alpha", "memory"]},
    )


def test_memory_compression_prunes_stale_merges_chunks_and_generates_summary() -> None:
    config = RAGConfig(rag_memory_compression_enabled=True, rag_memory_max_age_days=30)
    compressor = MemoryCompressor(config=config, max_summary_chars=180)
    records = [
        _memory("recent-a", "tenant-a", "user-1", "Alpha project requires concise weekly updates."),
        _memory("recent-b", "tenant-a", "user-1", "Alpha project prefers risk notes first."),
        _memory(
            "stale-a",
            "tenant-a",
            "user-1",
            "Old alpha memory should be pruned.",
            created_at=NOW - timedelta(days=90),
        ),
        _memory(
            "expired-a",
            "tenant-a",
            "user-1",
            "Expired alpha memory should be pruned.",
            expires_at=NOW - timedelta(seconds=1),
        ),
    ]

    result = compressor.compress(records, now=NOW)

    assert result.stats.input_count == 4
    assert result.stats.output_count == 1
    assert result.stats.stale_pruned == 2
    assert result.stats.merged_count == 1
    assert result.stats.summary_count == 1
    assert [record.memory_id for record in result.pruned_records] == ["stale-a", "expired-a"]

    summary = result.records[0]
    assert summary.scope == MemoryScope.COMPRESSION
    assert summary.status == MemoryStatus.TRUSTED
    assert summary.tenant_id == "tenant-a"
    assert summary.subject_id == "user-1"
    assert summary.compression["source_memory_ids"] == ["recent-a", "recent-b"]
    assert summary.compression["summary_chars"] < summary.compression["original_chars"]
    assert "project.alpha" in summary.text
    assert "Alpha project" in summary.text


def test_disabled_or_fallback_returns_records_unchanged_without_crash() -> None:
    config = RAGConfig(rag_memory_compression_enabled=False, rag_memory_max_age_days=1)
    records = [
        _memory(
            "old-but-preserved",
            "tenant-a",
            "user-1",
            "Disabled compression keeps baseline memory behavior.",
            created_at=NOW - timedelta(days=365),
        )
    ]

    result = MemoryCompressor(config=config).compress(records, now=NOW)

    assert result.records == records
    assert result.pruned_records == []
    assert result.stats.disabled is True
    assert result.stats.reason == "feature_disabled"
    assert result.stats.stale_pruned == 0


def test_compression_keeps_tenant_subject_and_scope_boundaries() -> None:
    config = RAGConfig(rag_memory_compression_enabled=True, rag_memory_max_age_days=30)
    records = [
        _memory("tenant-a-1", "tenant-a", "user-1", "Alpha detail one."),
        _memory("tenant-a-2", "tenant-a", "user-1", "Alpha detail two."),
        _memory("tenant-b-1", "tenant-b", "user-1", "Alpha detail cross tenant."),
        _memory("tenant-b-2", "tenant-b", "user-1", "Alpha detail second tenant."),
        _memory("subject-2-a", "tenant-a", "user-2", "Alpha detail other subject."),
        _memory("subject-2-b", "tenant-a", "user-2", "Alpha detail other subject two."),
        _memory(
            "session-a",
            "tenant-a",
            "user-1",
            "Session trace should not merge with user memory.",
            scope=MemoryScope.SESSION,
        ),
        _memory(
            "session-b",
            "tenant-a",
            "user-1",
            "Second session trace should stay scoped.",
            scope=MemoryScope.SESSION,
        ),
    ]

    result = MemoryCompressor(config=config).compress(records, now=NOW)

    assert result.stats.output_count == 4
    grouped_sources = {
        (record.tenant_id, record.subject_id, record.metadata["source_scope"]): set(
            record.compression["source_memory_ids"]
        )
        for record in result.records
    }
    assert grouped_sources[("tenant-a", "user-1", "user")] == {"tenant-a-1", "tenant-a-2"}
    assert grouped_sources[("tenant-b", "user-1", "user")] == {"tenant-b-1", "tenant-b-2"}
    assert grouped_sources[("tenant-a", "user-2", "user")] == {"subject-2-a", "subject-2-b"}
    assert grouped_sources[("tenant-a", "user-1", "session")] == {"session-a", "session-b"}


def test_memory_compression_config_and_capability_wiring_is_safe_default() -> None:
    config = RAGConfig()
    capability = CAPABILITY_REGISTRY["research.memory_compression"]

    assert config.rag_memory_compression_enabled is False
    assert config.rag_memory_max_age_days == 90
    assert capability.config_flag == "rag_memory_compression_enabled"
    assert capability.lifecycle_state == CapabilityLifecycle.PRODUCTION_READY
    assert capability.default_enabled is False
    assert capability.runtime_selectable is True
    assert capability.metadata is not None
    assert capability.metadata["ledger_feature_id"] == "105"
    assert capability.metadata["safe_default"] == "disabled"
    assert capability.metadata["eval_gate_evidence_source"] == "tests/test_memory_compression.py"

    disabled = resolve_capability("research.memory_compression", config=config)
    assert disabled.enabled is False
    assert disabled.reason == "flag_disabled"

    enabled = resolve_capability(
        "research.memory_compression",
        config=RAGConfig(rag_memory_compression_enabled=True),
        eval_gate_status=_passing_memory_compression_gate(),
        eval_gate_binding=_gate_binding("research.memory_compression"),
    )
    assert enabled.enabled is True
