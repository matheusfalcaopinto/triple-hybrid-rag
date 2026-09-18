from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

CAND = Path('/mnt/nvme1tb/.thr-completion-resume-20260911/id45-next-wave/draft/evaluation/candidate')
sys.path = [str(CAND / 'src'), '/mnt/nvme1tb/repos/triple-hybrid-rag/src', *sys.path]

from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding
from triple_hybrid_rag.evaluation.harness import publish_eval_gate
from triple_hybrid_rag.evaluation.graph_write_runtime import REQUIRED_METRICS, METRIC_THRESHOLDS

binding = EvalGateBinding(
    tenant_id='forged-tenant',
    config_fingerprint='0' * 64,
    model_fingerprint='1' * 64,
    corpus_fingerprint='2' * 64,
    schema_revision='3' * 64,
    code_revision='4' * 64,
)
metrics = {
    'serialization_violations': 0,
    'duplicate_effects': 0,
    'tenant_leaks': 0,
    'recovery_failures': 0,
    'provider_calls': 0,
    'p95_latency_ms': 1.0,
    'graph_write_operations_completed': 2,
    'graph_write_queue_rows_completed': 2,
    'graph_write_queue_rows_incomplete': 0,
    'graph_write_final_sequence': 1,
    'graph_write_expected_final_sequence': 1,
    'graph_write_effect_deltas': {'rag_audit_events': 2, 'rag_entities': 0},
    'restart_recovery_verified': True,
    'restart_recovery_failures': 0,
    'replay_duplicate_effects': 0,
    'controlled_degradation_detected': True,
    'feature_exercised': True,
    'real_provider_validation': True,
    'provider_calls_counted': True,
    'validation_tier': 'candidate_runtime_real_postgresql',
    'evaluation_mode': 'candidate_runtime',
    'threshold_version': 'graph_write_serialization.v1',
    'required_metrics': list(REQUIRED_METRICS),
    'metric_thresholds': METRIC_THRESHOLDS,
    'corpus_version': 'forged-corpus',
    'graph_write_runtime_context': {
        'evaluator': 'GraphWriteRuntimeEvalContext',
        'binding': asdict(binding),
        'tenant_a': 'forged-a',
        'tenant_b': 'forged-b',
        'fixture_entity_id': '00000000-0000-0000-0000-000000000000',
        'operation_prefix': 'forged',
        'required_metrics': list(REQUIRED_METRICS),
    },
    'promotion_eligible': True,
    'pass': True,
}
try:
    record = publish_eval_gate(
        'graph_write_serialization',
        metrics,
        config_overrides={'rag_graph_write_queue_enabled': True},
        tenant_id=binding.tenant_id,
        eval_gate_binding=binding,
    )
    result = {
        'status': 'accepted_forged_metrics',
        'record_status': record.status,
        'record_metrics': record.metrics,
        'metadata_binding': record.metadata.get('eval_gate_binding'),
    }
except Exception as exc:
    result = {'status': 'rejected', 'error_type': type(exc).__name__, 'error': str(exc)}
result['module_files'] = {
    'harness': __import__('triple_hybrid_rag.evaluation.harness', fromlist=['']).__file__,
    'graph_write_runtime': __import__('triple_hybrid_rag.evaluation.graph_write_runtime', fromlist=['']).__file__,
}
out = Path('.sisyphus/evidence/verification-resume-20260911/id45-evaluator-review-latest/probe_forged_binding_publication_result.json')
out.write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + '\n')
print(json.dumps(result, indent=2, sort_keys=True, default=str))
