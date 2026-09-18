from __future__ import annotations
import json, sys
from pathlib import Path
CAND = Path('/mnt/nvme1tb/.thr-completion-resume-20260911/id45-next-wave/draft/evaluation/candidate')
sys.path = [str(CAND / 'src'), '/mnt/nvme1tb/repos/triple-hybrid-rag/src', *sys.path]
from triple_hybrid_rag.cli_evaluation import _validate_eval_payload
from triple_hybrid_rag.evaluation.graph_write_runtime import REQUIRED_METRICS, METRIC_THRESHOLDS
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
    'graph_write_effect_deltas': {'rag_audit_events': 2},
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
    'promotion_eligible': True,
    'pass': True,
}
payload = {'mode': 'feature', 'feature': 'graph_write_serialization', 'metrics': metrics, 'pass': True}
try:
    _validate_eval_payload(payload)
    result={'status':'accepted_forged_metrics_without_runtime_context'}
except Exception as exc:
    result={'status':'rejected','error_type':type(exc).__name__,'error':str(exc)}
result['module_file']=__import__('triple_hybrid_rag.cli_evaluation', fromlist=['']).__file__
out=Path('.sisyphus/evidence/verification-resume-20260911/id45-evaluator-review-latest/probe_cli_forged_metrics_validation_result.json')
out.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
print(json.dumps(result, indent=2, sort_keys=True))
