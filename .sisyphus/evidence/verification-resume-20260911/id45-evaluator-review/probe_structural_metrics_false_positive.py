#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
import hashlib
from pathlib import Path

CANDIDATE = Path('/mnt/nvme1tb/.thr-completion-resume-20260911/id45-next-wave/draft/evaluation/candidate/src')
OUT = Path('.sisyphus/evidence/verification-resume-20260911/id45-evaluator-review/probe_structural_metrics_false_positive_result.json')
sys.path.insert(0, str(CANDIDATE))

from triple_hybrid_rag import cli_evaluation  # noqa: E402
from triple_hybrid_rag.evaluation import harness  # noqa: E402

metrics = {
    'serialization_violations': 0,
    'duplicate_effects': 0,
    'tenant_leaks': 0,
    'recovery_failures': 0,
    'provider_calls': 0,
    'p95_latency_ms': 1.0,
    'restart_recovery_verified': True,
    'restart_recovery_failures': 0,
    'controlled_degradation_detected': True,
    'feature_exercised': True,
    'real_provider_validation': True,
    'validation_tier': 'candidate_runtime_real_postgresql',
    'evaluation_mode': 'candidate_runtime',
    'threshold_version': 'graph_write_serialization.v1',
    'required_metrics': [
        'serialization_violations',
        'duplicate_effects',
        'tenant_leaks',
        'recovery_failures',
        'provider_calls',
        'p95_latency_ms',
    ],
    'promotion_eligible': True,
    'pass': True,
}
payload = {
    'command': 'eval',
    'mode': 'feature',
    'feature': 'graph_write_serialization',
    'pass': True,
    'metrics': metrics,
    'validation_tier': 'candidate_runtime_real_postgresql',
}
result = {
    'candidate_cli_evaluation_sha256': hashlib.sha256((CANDIDATE/'triple_hybrid_rag/cli_evaluation.py').read_bytes()).hexdigest(),
    'candidate_harness_sha256': hashlib.sha256((CANDIDATE/'triple_hybrid_rag/evaluation/harness.py').read_bytes()).hexdigest(),
    'input': 'hand_written_metrics_no_runtime_context_no_db_artifact',
}
try:
    cli_evaluation._validate_eval_payload(payload)  # type: ignore[attr-defined]
    result['cli_validate_eval_payload'] = 'accepted'
except Exception as exc:
    result['cli_validate_eval_payload'] = f'rejected:{type(exc).__name__}:{exc}'
try:
    record = harness.publish_eval_gate('graph_write_serialization', metrics)
    result['harness_publish_eval_gate'] = {
        'status': 'accepted',
        'record_status': record.status,
        'record_metrics_keys': sorted(record.metrics),
        'metadata_validation_tier': record.metadata.get('validation_tier'),
    }
except Exception as exc:
    result['harness_publish_eval_gate'] = {'status': 'rejected', 'error_type': type(exc).__name__, 'error': str(exc)}
OUT.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
print(json.dumps(result, sort_keys=True))
