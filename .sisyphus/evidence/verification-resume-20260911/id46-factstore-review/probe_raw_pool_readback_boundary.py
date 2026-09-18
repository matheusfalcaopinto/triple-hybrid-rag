from __future__ import annotations

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

BASE = Path('/mnt/nvme1tb/.thr-completion-resume-20260911/id46-next-wave/fact-store')
SRC = BASE / 'live-overlay-20260911215758' / 'src'
sys.path = [str(SRC), '/mnt/nvme1tb/repos/triple-hybrid-rag/src', *sys.path]

from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.fact_promotion import CandidateFactRecord
import triple_hybrid_rag.graph.fact_promotion_db as mod
from triple_hybrid_rag.graph.fact_promotion_db import AsyncPostgresGraphFactStore

class Tx:
    async def __aenter__(self): return self
    async def __aexit__(self, *exc): return False
class Conn:
    def transaction(self): return Tx()
    async def execute(self, *args): return 'OK'
class RawPool:
    @asynccontextmanager
    async def acquire(self, **kwargs):
        yield Conn()

def candidate(tenant_id: str) -> CandidateFactRecord:
    fact_id=str(uuid4())
    ev=EvidenceLink(
        evidence_id='ev', tenant_id=tenant_id, owner_type=ArtifactKind.RELATION, owner_id=fact_id,
        document_id=str(uuid4()), chunk_id=str(uuid4()), span_offsets=SpanOffsets(char_start=0,char_end=1),
        weight=1.0, extractor_id='e', model_id='m', provider='p', provider_version='v', citation_label='c'
    )
    return CandidateFactRecord(
        fact_id=fact_id, tenant_id=tenant_id, document_id=ev.document_id, chunk_id=ev.chunk_id,
        subject='s', predicate='RELATED_TO', object_value='o', confidence=0.5, evidence_links=[ev],
        extractor_id='e', extractor_version='v', model_id='m', provider='p', provider_version='v'
    )

async def main():
    store=AsyncPostgresGraphFactStore(RawPool())
    cand=candidate('tenant-a')
    original=mod.AsyncPostgresGraphFactStore._put_candidate
    async def noop(self, conn, candidate, *, merge_existing):
        return None
    mod.AsyncPostgresGraphFactStore._put_candidate=noop
    try:
        try:
            await store.put_candidate(cand)
            outcome={'status':'unexpected_pass'}
        except Exception as exc:
            outcome={'status':'confirmed_error','error_type':type(exc).__name__,'error':str(exc)}
    finally:
        mod.AsyncPostgresGraphFactStore._put_candidate=original
    outcome.update({
        'module_file': mod.__file__,
        'scenario':'AsyncPostgresGraphFactStore constructed with raw pool; put_candidate scopes write by candidate.tenant_id, then get_candidate uses self.pool with no tenant context',
        'source': str(SRC / 'triple_hybrid_rag/graph/fact_promotion_db.py'),
    })
    out=Path('.sisyphus/evidence/verification-resume-20260911/id46-factstore-review/probe_raw_pool_readback_boundary_result.json')
    out.write_text(json.dumps(outcome, indent=2, sort_keys=True)+'\n')
    print(json.dumps(outcome, indent=2, sort_keys=True))

asyncio.run(main())
