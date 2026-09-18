from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys

WORK = Path('/tmp/id46-obsidian-current-work')
sys.path.insert(0, str(WORK / 'src'))
sys.path.insert(0, str(WORK / 'tests'))

from test_obsidian_sync import FakeObsidianConn, _note, _request, _service, _manifest  # type: ignore

async def main() -> None:
    conn = FakeObsidianConn()
    old_alpha = _note('Projects/Alpha.md', '# Alpha\nold body')
    new_alpha = _note('Projects/Alpha.md', '# Alpha\nnew body')
    manifest = _manifest(['Projects/Alpha.md'], vault_id='vault-1')
    await _service(conn).sync(_request([old_alpha], manifest=manifest))
    old_child_ids = set(conn.child_chunks)
    await _service(conn).sync(_request([new_alpha], manifest=manifest))
    children = []
    for child_id, child in conn.child_chunks.items():
        obs = child['metadata']['obsidian']
        children.append({
            'id': str(child_id),
            'is_old_child': child_id in old_child_ids,
            'text': child['text'],
            'source_hash': obs.get('source_hash'),
            'stale': obs.get('stale'),
        })
    print(json.dumps({
        'scenario': 'same note changed source hash, same manifest path',
        'child_count': len(children),
        'children': children,
        'old_children_still_active': [row for row in children if row['is_old_child'] and row['stale'] is not True],
        'verdict': 'old_chunks_active' if any(row['is_old_child'] and row['stale'] is not True for row in children) else 'old_chunks_staled',
    }, indent=2, sort_keys=True))

asyncio.run(main())
