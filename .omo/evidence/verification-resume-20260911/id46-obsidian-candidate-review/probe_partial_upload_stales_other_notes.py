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
    alpha = _note('Projects/Alpha.md', '# Alpha')
    beta = _note('Projects/Beta.md', '# Beta')
    await _service(conn).sync(_request([alpha, beta], manifest=_manifest(['Projects/Alpha.md', 'Projects/Beta.md'], vault_id='vault-1')))
    before = {doc['metadata']['obsidian']['note_path']: doc['metadata']['obsidian'].get('stale') for doc in conn.documents.values()}
    result = await _service(conn).sync(_request([alpha], manifest=_manifest(['Projects/Alpha.md'], vault_id='vault-1')))
    after_docs = {doc['metadata']['obsidian']['note_path']: doc['metadata']['obsidian'].get('stale') for doc in conn.documents.values()}
    stale_child_by_path = {}
    for child in conn.child_chunks.values():
        obs = child['metadata']['obsidian']
        stale_child_by_path.setdefault(obs['note_path'], set()).add(obs.get('stale'))
    print(json.dumps({
        'scenario': 'full two-note sync, then submitted manifest containing only Alpha',
        'before_document_stale_flags': before,
        'sync_result': result.to_json_dict(),
        'after_document_stale_flags': after_docs,
        'after_child_stale_flags_by_path': {k: sorted(map(str, v)) for k, v in stale_child_by_path.items()},
        'verdict': 'other_note_staled' if after_docs.get('Projects/Beta.md') is True else 'other_note_preserved',
    }, indent=2, sort_keys=True))

asyncio.run(main())
