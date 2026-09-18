from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.fact_promotion import CandidateFactRecord, CandidateFactStatus
from triple_hybrid_rag.graph.fact_promotion_db import AsyncPostgresGraphFactStore
from triple_hybrid_rag.tenant import get_current_tenant_id

class Conn:
    def __init__(self):
        self.executed=[]
        self.fetches=[]
    async def execute(self, query, *args):
        self.executed.append((query, args, get_current_tenant_id()))
        return 'OK'
    async def fetchrow(self, query, *args):
        self.fetches.append((query, args, get_current_tenant_id()))
        if 'FROM rag_candidate_facts' in query and 'SELECT confidence' in query:
            return None
        if 'FROM rag_candidate_facts' in query and 'SELECT *' in query:
            return {
                'fact_id': args[1], 'tenant_id': args[0], 'document_id': args[2] if len(args)>2 else DOC,
                'chunk_id': CHUNK, 'occurrence_id': None, 'subject': 'A', 'predicate': 'RELATED_TO',
                'object_value': 'B', 'confidence': 0.8, 'extractor_id': 'extractor', 'model_id': 'model',
                'provider': 'provider', 'status': CandidateFactStatus.CANDIDATE_PENDING.value,
                'promoted_relation_id': None, 'review_required': False, 'created_at': datetime(2026,9,11,12,0,0),
                'metadata': self.last_candidate_metadata,
            }
        if 'FROM rag_evidence_links' in query:
            return None
        if 'FROM rag_chunk_occurrences' in query:
            return None
        return None
    @property
    def last_candidate_metadata(self):
        for query,args,_tenant in reversed(self.executed):
            if 'INSERT INTO rag_candidate_facts' in query:
                return json.loads(args[18])
        return {}

class Pool:
    def __init__(self, conn):
        self.conn=conn
    @asynccontextmanager
    async def acquire(self, **kwargs):
        yield self.conn

TENANT_A='tenant-a'; TENANT_B='tenant-b'; DOC=str(uuid4()); CHUNK=str(uuid4())

def make_candidate():
    ev=EvidenceLink(evidence_id='cross-tenant-evidence', tenant_id=TENANT_B, owner_type=ArtifactKind.RELATION, owner_id='owner-b', document_id=DOC, chunk_id=CHUNK, occurrence_id=None, span_offsets=SpanOffsets(page_start=1,page_end=1,char_start=1,char_end=2), weight=0.7, extractor_id='extractor', model_id='model', provider='provider', provider_version='v1', citation_label='[x]')
    return CandidateFactRecord(fact_id=str(uuid4()), tenant_id=TENANT_A, document_id=DOC, chunk_id=CHUNK, subject='A', predicate='RELATED_TO', object_value='B', confidence=0.8, evidence_links=[ev], extractor_id='extractor', extractor_version='v1', model_id='model', provider='provider', provider_version='v1', occurrence_id=None, created_at=datetime(2026,9,11,12,0,0), metadata={'owner_id':'owner-a'})

async def main():
    conn=Conn(); store=AsyncPostgresGraphFactStore(Pool(conn))
    status='unknown'; error=None
    try:
        await store.put_candidate(make_candidate())
        status='accepted_public_put_candidate'
    except Exception as exc:
        status='rejected'; error={'type':type(exc).__name__, 'message':str(exc)}
    evidence_tenant_args=[args[1] for query,args,_ in conn.executed if 'rag_evidence_links' in query]
    candidate_tenant_args=[args[1] for query,args,_ in conn.executed if 'rag_candidate_facts' in query]
    current_tenants=[tenant for _query,_args,tenant in conn.executed]
    Path(__file__).with_name('probe_public_mixed_evidence_tenant_round2_result.json').write_text(json.dumps({'status':status,'error':error,'candidate_tenant':TENANT_A,'evidence_tenant':TENANT_B,'evidence_insert_tenant_args':evidence_tenant_args,'candidate_insert_tenant_args':candidate_tenant_args,'current_tenant_seen_during_execute':current_tenants}, indent=2, sort_keys=True)+'\n')
asyncio.run(main())
