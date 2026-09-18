from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.fact_promotion import CandidateFactRecord
from triple_hybrid_rag.graph.fact_promotion_db import AsyncPostgresGraphFactStore

class RecordingConn:
    def __init__(self) -> None:
        self.executed: list[tuple[str, tuple[object, ...]]] = []
        self.fetches: list[tuple[str, tuple[object, ...]]] = []

    async def fetchrow(self, query: str, *args: object):
        self.fetches.append((query, args))
        if 'FROM rag_candidate_facts' in query:
            return None
        if 'FROM rag_evidence_links' in query:
            return None
        if 'FROM rag_chunk_occurrences' in query:
            return None
        return None

    async def execute(self, query: str, *args: object) -> str:
        self.executed.append((query, args))
        return 'OK'

async def main() -> None:
    tenant_a = 'tenant-a'
    tenant_b = 'tenant-b'
    doc_id = str(uuid4())
    chunk_id = str(uuid4())
    evidence = EvidenceLink(
        evidence_id='cross-tenant-evidence',
        tenant_id=tenant_b,
        owner_type=ArtifactKind.RELATION,
        owner_id='owner-b',
        document_id=doc_id,
        chunk_id=chunk_id,
        occurrence_id=None,
        span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=1, char_end=2),
        weight=0.7,
        extractor_id='extractor',
        model_id='model',
        provider='provider',
        provider_version='v1',
        citation_label='[x]',
    )
    candidate = CandidateFactRecord(
        fact_id=str(uuid4()),
        tenant_id=tenant_a,
        document_id=doc_id,
        chunk_id=chunk_id,
        subject='A',
        predicate='RELATED_TO',
        object_value='B',
        confidence=0.8,
        evidence_links=[evidence],
        extractor_id='extractor',
        extractor_version='v1',
        model_id='model',
        provider='provider',
        provider_version='v1',
        occurrence_id=None,
        created_at=datetime(2026, 9, 11, 12, 0, tzinfo=UTC),
        metadata={'owner_id': 'owner-a'},
    )
    conn = RecordingConn()
    status = 'unknown'
    error = None
    try:
        await AsyncPostgresGraphFactStore(object())._put_candidate(conn, candidate, merge_existing=True)
        status = 'accepted_mixed_tenant_evidence'
    except Exception as exc:  # noqa: BLE001 - verifier probe records exact behavior
        status = 'rejected'
        error = {'type': type(exc).__name__, 'message': str(exc)}
    evidence_tenant_args = []
    candidate_tenant_args = []
    for query, args in conn.executed:
        if 'rag_evidence_links' in query:
            evidence_tenant_args.append(args[1] if len(args) > 1 else None)
        if 'rag_candidate_facts' in query:
            candidate_tenant_args.append(args[1] if len(args) > 1 else None)
    Path(__file__).with_name('probe_mixed_evidence_tenant_result.json').write_text(json.dumps({
        'status': status,
        'error': error,
        'candidate_tenant': tenant_a,
        'evidence_tenant': tenant_b,
        'evidence_insert_tenant_args': evidence_tenant_args,
        'candidate_insert_tenant_args': candidate_tenant_args,
        'executed_count': len(conn.executed),
        'fetch_count': len(conn.fetches),
    }, indent=2, sort_keys=True) + '\n')

asyncio.run(main())
