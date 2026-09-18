import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path

BASE = Path('/mnt/nvme1tb/.thr-completion-resume-20260911/id45-next-wave/draft/evaluation')
CANDIDATE_SRC = BASE / 'candidate' / 'src'
OUT = Path('.sisyphus/evidence/verification-resume-20260911/id45-evaluator-review/probe_evaluator_migration_status_result.json')
sys.path.insert(0, str(Path('/mnt/nvme1tb/repos/triple-hybrid-rag/src')))
sys.path.insert(0, str(CANDIDATE_SRC))

async def main():
    import asyncpg
    from triple_hybrid_rag.migrations import discover_migrations, migration_status

    dsn = os.environ.get('THR_QUEUE_CONCURRENCY_DATABASE_URL') or os.environ.get('THR_WHEEL_TEST_DATABASE_URL') or os.environ.get('DATABASE_URL')
    result = {
        'candidate_src': str(CANDIDATE_SRC),
        'dsn_env_present': bool(dsn),
        'module_sha256': hashlib.sha256((CANDIDATE_SRC / 'triple_hybrid_rag/migrations.py').read_bytes()).hexdigest(),
    }
    if not dsn:
        result['status'] = 'missing_dsn'
        OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=1)
    try:
        async with pool.acquire() as conn:
            migrations = discover_migrations()
            states = await migration_status(conn, migrations)
            result.update({
                'status': 'ok',
                'migration_count': len(migrations),
                'state_count': len(states),
                'versions': [getattr(m, 'version', None) for m in migrations],
                'applied_count': sum(1 for s in states if s.get('applied')),
                'unapplied': [str(s.get('name') or s.get('version')) for s in states if not s.get('applied')],
                'has_v14': any(getattr(m, 'version', None) == 14 for m in migrations),
                'all_applied': bool(states) and all(bool(s.get('applied')) for s in states),
                'state_preview': states[:5],
                'state_tail': states[-5:],
            })
    except Exception as exc:
        result.update({'status': 'error', 'error_type': type(exc).__name__, 'error': str(exc)})
    finally:
        await pool.close()
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + '\n')
    print(json.dumps(result, indent=2, sort_keys=True, default=str))

asyncio.run(main())
