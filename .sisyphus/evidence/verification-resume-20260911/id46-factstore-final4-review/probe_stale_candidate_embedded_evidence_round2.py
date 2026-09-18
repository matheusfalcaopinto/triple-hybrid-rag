from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path

from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.fact_promotion import CandidateFactRecord
from triple_hybrid_rag.graph.fact_promotion_db import AsyncPostgresGraphFactStore

TENANT='tenant-a'
DOC='00000000-0000-0000-0000-000000000101'
CHUNK='00000000-0000-0000-0000-000000000102'
OCC='00000000-0000-0000-0000-000000000103'
FACT='00000000-0000-0000-0000-000000000201'

def evidence(label: str, quote: str, occurrence_id: str | None) -> EvidenceLink:
    return EvidenceLink(
        evidence_id='ev-a', tenant_id=TENANT, owner_type=ArtifactKind.RELATION,
        owner_id='owner-a', document_id=DOC, chunk_id=CHUNK, occurrence_id=occurrence_id,
        span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=0, char_end=4),
        weight=0.9, extractor_id='extractor', model_id='model', provider='provider',
        provider_version='v1', citation_label=label, created_at=datetime(2026,9,11,12,0,0),
        metadata={'quote': quote},
    )

class Conn:
    def __init__(self):
        self.candidate_metadata=None
    async def execute(self, query: str, *args):
        if 'INSERT INTO rag_candidate_facts' in query:
            self.candidate_metadata=json.loads(args[18])
        return 'OK'
    async def fetchrow(self, query: str, *args):
        if 'FROM rag_candidate_facts' in query:
            old = evidence('[old]', 'old quote', OCC).to_dict()
            return {'confidence': 0.1, 'metadata': {'evidence_links':[old]}, 'evidence_ids':['ev-a'], 'occurrence_id': None}
        if 'FROM rag_evidence_links' in query:
            return {'occurrence_id': OCC}
        if 'FROM rag_chunk_occurrences' in query:
            return {'document_id': DOC, 'chunk_id': CHUNK}
        return None

async def main():
    conn=Conn()
    candidate=CandidateFactRecord(
        fact_id=FACT, tenant_id=TENANT, document_id=DOC, chunk_id=CHUNK,
        subject='Acme', predicate='RELATED_TO', object_value='Atlas', confidence=0.8,
        evidence_links=[evidence('[new]', 'new quote', None)], extractor_id='extractor',
        extractor_version='v1', model_id='model', provider='provider', provider_version='v1',
        occurrence_id=None, created_at=datetime(2026,9,11,12,0,0), metadata={'owner_id':'owner-a'},
    )
    await AsyncPostgresGraphFactStore(object())._put_candidate(conn, candidate, merge_existing=True)
    stored=conn.candidate_metadata['evidence_links'][0]
    Path(__file__).with_name('probe_stale_candidate_embedded_evidence_round2_result.json').write_text(json.dumps({
        'status': 'stale_embedded_evidence_retained' if stored.get('citation_label') == '[old]' else 'latest_embedded_evidence_used',
        'stored_citation_label': stored.get('citation_label'),
        'stored_quote': stored.get('metadata', {}).get('quote'),
        'stored_occurrence_id': stored.get('occurrence_id'),
        'expected_latest_citation_label': '[new]',
        'expected_latest_quote': 'new quote',
    }, indent=2, sort_keys=True)+'\n')
asyncio.run(main())
