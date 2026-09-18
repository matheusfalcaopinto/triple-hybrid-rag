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
import triple_hybrid_rag.graph.fact_promotion_db as mod

class FakeRow(dict):
    pass

class FakeConn:
    def __init__(self, *, doc_id: str, chunk_id: str, occurrence_id: str):
        self.doc_id = doc_id
        self.chunk_id = chunk_id
        self.occurrence_id = occurrence_id
        self.executes = []
        self.fetches = []
    async def fetchrow(self, query: str, *args):
        self.fetches.append((query, args))
        if 'FROM rag_chunk_occurrences' in query:
            return FakeRow({'document_id': self.doc_id, 'chunk_id': self.chunk_id})
        return None
    async def execute(self, query: str, *args):
        self.executes.append((query, args))
        return 'OK'

async def main():
    tenant_id='tenant-a'
    doc_id=str(uuid4())
    chunk_id=str(uuid4())
    prior_occurrence=str(uuid4())
    same_evidence_id='same-evidence-id'
    incoming = EvidenceLink(
        evidence_id=same_evidence_id,
        tenant_id=tenant_id,
        owner_type=ArtifactKind.RELATION,
        owner_id=str(uuid4()),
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
        created_at=datetime.now(UTC).replace(tzinfo=None),
    )
    conn=FakeConn(doc_id=doc_id, chunk_id=chunk_id, occurrence_id=prior_occurrence)
    await mod._upsert_evidence(conn, incoming)
    q,args=conn.executes[-1]
    result={
        'status':'confirmed_risk',
        'module_file': mod.__file__,
        'scenario':'existing rag_evidence_links row has same tenant/evidence_id and non-null occurrence; incoming same EvidenceLink ID omits occurrence_id',
        'incoming_occurrence_arg': args[23],
        'on_conflict_clause_contains_replace_with_excluded_occurrence': 'occurrence_id = EXCLUDED.occurrence_id' in q,
        'preserve_prior_occurrence_clause_present': 'COALESCE(EXCLUDED.occurrence_id' in q or 'COALESCE(rag_evidence_links.occurrence_id' in q,
        'same_evidence_id': same_evidence_id,
        'prior_occurrence_reference': prior_occurrence,
        'source': str(SRC / 'triple_hybrid_rag/graph/fact_promotion_db.py'),
    }
    out=Path('.sisyphus/evidence/verification-resume-20260911/id46-factstore-review/probe_same_evidence_link_occurrence_clear_result.json')
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps(result, indent=2, sort_keys=True))

asyncio.run(main())
