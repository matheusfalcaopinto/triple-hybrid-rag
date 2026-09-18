from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, UTC
from pathlib import Path
from uuid import uuid4

BASE = Path('/mnt/nvme1tb/.thr-completion-resume-20260911/id46-next-wave/fact-store')
SRC = BASE / 'live-overlay-20260911215758' / 'src'
sys.path = [str(SRC), '/mnt/nvme1tb/repos/triple-hybrid-rag/src', *sys.path]

from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.fact_promotion import CandidateFactRecord
import triple_hybrid_rag.graph.fact_promotion_db as mod
from triple_hybrid_rag.graph.fact_promotion_db import AsyncPostgresGraphFactStore

class FakeRow(dict):
    pass

class FakeConn:
    def __init__(self, *, tenant_id: str, fact_id: str, doc_id: str, chunk_id: str, occurrence_id: str):
        self.tenant_id = tenant_id
        self.fact_id = fact_id
        self.doc_id = doc_id
        self.chunk_id = chunk_id
        self.occurrence_id = occurrence_id
        self.executes = []
        self.fetches = []
    async def fetchrow(self, query: str, *args):
        self.fetches.append((query, args))
        if 'FROM rag_candidate_facts' in query:
            return FakeRow({
                'confidence': 0.8,
                'metadata': json.dumps({'occurrence_id': self.occurrence_id, 'evidence_links': []}),
                'evidence_ids': [],
                'occurrence_id': self.occurrence_id,
            })
        if 'FROM rag_chunk_occurrences' in query:
            return FakeRow({'document_id': self.doc_id, 'chunk_id': self.chunk_id})
        raise AssertionError(query)
    async def execute(self, query: str, *args):
        self.executes.append((query, args))
        return 'OK'


def candidate(*, tenant_id: str, fact_id: str, doc_id: str, chunk_id: str) -> CandidateFactRecord:
    ev = EvidenceLink(
        evidence_id='new-evidence-with-omitted-occurrence',
        tenant_id=tenant_id,
        owner_type=ArtifactKind.RELATION,
        owner_id=fact_id,
        document_id=doc_id,
        chunk_id=chunk_id,
        span_offsets=SpanOffsets(char_start=0, char_end=4),
        weight=1.0,
        extractor_id='extractor',
        model_id='model',
        provider='provider',
        provider_version='v1',
        citation_label='citation',
        occurrence_id=None,
    )
    return CandidateFactRecord(
        fact_id=fact_id,
        tenant_id=tenant_id,
        document_id=doc_id,
        chunk_id=chunk_id,
        subject='Subject',
        predicate='RELATED_TO',
        object_value='Object',
        confidence=0.7,
        evidence_links=[ev],
        extractor_id='extractor',
        extractor_version='v1',
        model_id='model',
        provider='provider',
        provider_version='v1',
        occurrence_id=None,
        created_at=datetime.now(UTC).replace(tzinfo=None),
        metadata={'owner_id': 'owner'},
    )

async def main():
    tenant_id='tenant-a'
    fact_id=str(uuid4())
    doc_id=str(uuid4())
    chunk_id=str(uuid4())
    occurrence_id=str(uuid4())
    conn=FakeConn(tenant_id=tenant_id,fact_id=fact_id,doc_id=doc_id,chunk_id=chunk_id,occurrence_id=occurrence_id)
    captured=[]
    original=mod._upsert_evidence
    async def capture_evidence(c, evidence):
        captured.append(evidence.to_dict())
        await original(c, evidence)
    mod._upsert_evidence=capture_evidence
    try:
        store=AsyncPostgresGraphFactStore.__new__(AsyncPostgresGraphFactStore)
        await store._put_candidate(conn, candidate(tenant_id=tenant_id, fact_id=fact_id, doc_id=doc_id, chunk_id=chunk_id), merge_existing=False)
    finally:
        mod._upsert_evidence=original
    inserts = [{'query': q, 'args': list(map(str, args))} for q,args in conn.executes]
    candidate_insert = next((item for item in conn.executes if 'INSERT INTO rag_candidate_facts' in item[0]), None)
    metadata_raw = None
    if candidate_insert:
        for arg in candidate_insert[1]:
            if isinstance(arg, str) and '"graph_fact_promotion"' in arg and '"evidence_links"' in arg:
                metadata_raw = arg
                break
    metadata_arg = json.loads(metadata_raw) if metadata_raw else None
    result={
        'status':'confirmed' if candidate_insert else 'candidate_insert_not_found',
        'module_file': mod.__file__,
        'source': str(SRC / 'triple_hybrid_rag/graph/fact_promotion_db.py'),
        'scenario':'save_candidate merge_existing=False, existing row has occurrence_id, incoming candidate/evidence omit occurrence_id',
        'inherited_candidate_occurrence': occurrence_id,
        'captured_evidence_occurrence_before_upsert': captured[0]['occurrence_id'] if captured else None,
        'serialized_candidate_metadata_occurrence': metadata_arg.get('occurrence_id') if metadata_arg else None,
        'serialized_metadata_evidence_occurrence': metadata_arg['evidence_links'][0].get('occurrence_id') if metadata_arg and metadata_arg.get('evidence_links') else None,
        'candidate_insert_occurrence_arg': candidate_insert[1][4] if candidate_insert else None,
        'execute_count': len(conn.executes),
        'fetch_count': len(conn.fetches),
        'execute_summaries': [{'contains_candidate_insert': 'INSERT INTO rag_candidate_facts' in q, 'contains_evidence_insert': 'INSERT INTO rag_evidence_links' in q, 'arg_count': len(args)} for q,args in conn.executes],
    }
    out=Path('.sisyphus/evidence/verification-resume-20260911/id46-factstore-review/probe_inherited_occurrence_evidence_gap_result.json')
    out.write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + '\n')
    print(json.dumps(result, indent=2, sort_keys=True, default=str))

asyncio.run(main())
