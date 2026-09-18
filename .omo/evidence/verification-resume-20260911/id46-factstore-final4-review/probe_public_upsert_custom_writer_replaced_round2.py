from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from uuid import UUID

import triple_hybrid_rag.graph.fact_promotion_db as module
from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.fact_promotion import CanonicalGraphFact
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.types import RelationType

TENANT='tenant-a'
REL='00000000-0000-0000-0000-000000000301'
FACT='00000000-0000-0000-0000-000000000201'
OCC='00000000-0000-0000-0000-000000000103'
DOC='00000000-0000-0000-0000-000000000101'
CHUNK='00000000-0000-0000-0000-000000000102'

class Tx:
    async def __aenter__(self): return None
    async def __aexit__(self, *args): return None

class Conn:
    def transaction(self): return Tx()
    async def execute(self, *args): return 'OK'
    async def fetchval(self, *args): return False
    async def fetchrow(self, query, *args):
        if 'FROM rag_relations' in query:
            return {'id': UUID(REL), 'tenant_id': TENANT, 'relation_type': RelationType.RELATED_TO.value, 'confidence': 0.7, 'metadata': {'subject':'Acme','predicate':'RELATED_TO','object_value':'Atlas','canonical_subject':'acme','canonical_predicate':'RELATED_TO','canonical_object':'atlas','candidate_fact_ids':[FACT], 'evidence_links': [evidence().to_dict()]}, 'created_at': datetime(2026,9,11,12,0,0)}
        return None

class Pool:
    def __init__(self): self.conn=Conn()
    @asynccontextmanager
    async def acquire(self, **kwargs): yield self.conn

class CustomWriterNoBind:
    def __init__(self): self.calls=0
    async def create_relation(self, relation):
        self.calls += 1
        return type('Created', (), {'id': UUID(REL)})()

class ReplacementWriter:
    calls=0
    def __init__(self, pool): self.pool=pool
    async def create_relation(self, relation):
        type(self).calls += 1
        return type('Created', (), {'id': UUID(REL)})()

def evidence():
    return EvidenceLink(evidence_id='ev-a', tenant_id=TENANT, owner_type=ArtifactKind.RELATION, owner_id='owner-a', document_id=DOC, chunk_id=CHUNK, occurrence_id=OCC, span_offsets=SpanOffsets(page_start=1,page_end=1,char_start=0,char_end=4), weight=0.8, extractor_id='extractor', model_id='model', provider='provider', provider_version='v1', citation_label='[ev]')

async def main():
    original = module.PostgresCanonicalGraphWriter
    module.PostgresCanonicalGraphWriter = ReplacementWriter
    custom = CustomWriterNoBind()
    try:
        store = module.AsyncPostgresGraphFactStore(TenantScopedPool(Pool(), TENANT), canonical_writer=custom)
        fact = CanonicalGraphFact(relation_id=REL, tenant_id=TENANT, subject='Acme', predicate='RELATED_TO', object_value='Atlas', confidence=0.7, evidence_links=[evidence()], candidate_fact_ids=[FACT], valid_from=datetime(2026,9,11,12,0,0))
        await store.upsert_canonical(fact)
    finally:
        module.PostgresCanonicalGraphWriter = original
    Path(__file__).with_name('probe_public_upsert_custom_writer_replaced_round2_result.json').write_text(json.dumps({'status':'custom_writer_replaced' if custom.calls == 0 and ReplacementWriter.calls == 1 else 'custom_writer_preserved', 'custom_writer_calls': custom.calls, 'replacement_writer_calls': ReplacementWriter.calls}, indent=2, sort_keys=True)+'\n')

asyncio.run(main())
