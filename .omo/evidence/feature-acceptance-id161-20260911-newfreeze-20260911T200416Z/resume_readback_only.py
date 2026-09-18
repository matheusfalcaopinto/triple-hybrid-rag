from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

import execute_id161_newfreeze as ex


async def main() -> int:
    env, dsn, binding = ex._launcher_env()
    evidence = Path(__file__).resolve().parent
    report_path = evidence / 'execution-report.json'
    report = json.loads(report_path.read_text())
    publish_result = json.loads((evidence / 'publish-result.json').read_text())
    run_id = publish_result.get('run_id') or report.get('manifest', {}).get('run_id')
    db = await ex._db_readback(dsn, run_id)
    loader = await ex._loader_readback(dsn)
    tenant_a_gate = db['tenant_a']['gate'] or {}
    tenant_b = db['tenant_b']
    assertions = {
        'tenant_a_latest_run_id_matches_publication': tenant_a_gate.get('latest_run_id') == run_id,
        'tenant_a_gate_status_passing': tenant_a_gate.get('status') == 'passing',
        'tenant_b_does_not_see_tenant_a_gate_run': tenant_b.get('exact_tenant_a_run_visible') is None,
        'tenant_b_gate_not_tenant_a_latest': not tenant_b.get('gate') or tenant_b['gate'].get('latest_run_id') != run_id,
        'tenant_b_negative_import_failed': report['negative_results']['tenant_b_negative_expected_failed'],
        'tamper_negative_failed': report['negative_results']['tamper_negative_expected_failed'],
        'binding_uses_main_database_url': binding['database_url_is_main_thr_completion_55439'],
        'rag_strategy_alpha': binding['rag_strategy'] == 'alpha',
    }
    report['runtime_binding'] = binding
    report['db_readback'] = db
    report['loader_readback'] = loader
    report['assertions'] = assertions
    report['failed_assertions'] = [k for k, v in assertions.items() if not v]
    report['status'] = 'pass' if not report['failed_assertions'] else 'fail'
    report['readback_resumed_at'] = datetime.now(timezone.utc).isoformat()
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + '\n')
    summary = {
        'status': report['status'],
        'evidence_dir': str(evidence),
        'run_id': run_id,
        'tenant_a_gate_status': tenant_a_gate.get('status'),
        'tenant_a_latest_run_id': tenant_a_gate.get('latest_run_id'),
        'tenant_b_gate': tenant_b.get('gate'),
        'tenant_b_exact_tenant_a_run_visible': tenant_b.get('exact_tenant_a_run_visible'),
        'failed_assertions': report['failed_assertions'],
    }
    (evidence / 'readback-resume-summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + '\n')
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0 if report['status'] == 'pass' else 2


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))
