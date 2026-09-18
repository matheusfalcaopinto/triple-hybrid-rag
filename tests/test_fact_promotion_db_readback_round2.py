from __future__ import annotations

import json
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime
from typing import Any
from uuid import UUID

import pytest

from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.fact_promotion import CandidateFactRecord, CanonicalGraphFact
from triple_hybrid_rag.graph.fact_promotion_db import AsyncPostgresGraphFactStore
from triple_hybrid_rag.tenant import ConnectionBoundPool, TenantScopedPool, TenantScopeError
from triple_hybrid_rag.types import RelationType

TENANT = "tenant-a"
DOC_ID = "00000000-0000-0000-0000-000000000101"
CHUNK_ID = "00000000-0000-0000-0000-000000000102"
OCCURRENCE_ID = "00000000-0000-0000-0000-000000000103"
FACT_ID = "00000000-0000-0000-0000-000000000201"
RELATION_ID = "00000000-0000-0000-0000-000000000301"


def _evidence(
    evidence_id: str, *, occurrence_id: str | None = None, tenant_id: str = TENANT
) -> EvidenceLink:
    return EvidenceLink(
        evidence_id=evidence_id,
        tenant_id=tenant_id,
        owner_type=ArtifactKind.RELATION,
        owner_id=f"owner-{evidence_id}",
        document_id=DOC_ID,
        chunk_id=CHUNK_ID,
        occurrence_id=occurrence_id,
        span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=0, char_end=4),
        weight=0.9,
        extractor_id="extractor",
        model_id="model",
        provider="provider",
        provider_version="v1",
        citation_label=f"[{evidence_id}]",
        created_at=datetime(2026, 9, 11, 12, 0, 0),
        metadata={"quote": evidence_id},
    )


def _candidate(evidence_links: list[EvidenceLink]) -> CandidateFactRecord:
    return CandidateFactRecord(
        fact_id=FACT_ID,
        tenant_id=TENANT,
        document_id=DOC_ID,
        chunk_id=CHUNK_ID,
        subject="Acme",
        predicate="RELATED_TO",
        object_value="Atlas",
        confidence=0.8,
        evidence_links=evidence_links,
        extractor_id="extractor",
        extractor_version="v1",
        model_id="model",
        provider="provider",
        provider_version="v1",
    )


def _candidate_readback_row(candidate: CandidateFactRecord) -> dict[str, Any]:
    return {
        "fact_id": UUID(candidate.fact_id),
        "tenant_id": candidate.tenant_id,
        "document_id": UUID(candidate.document_id),
        "chunk_id": UUID(candidate.chunk_id),
        "subject": candidate.subject,
        "predicate": candidate.predicate,
        "object_value": candidate.object_value,
        "confidence": candidate.confidence,
        "extractor_id": candidate.extractor_id,
        "model_id": candidate.model_id,
        "provider": candidate.provider,
        "status": "candidate_pending",
        "promoted_relation_id": None,
        "review_required": False,
        "created_at": datetime(2026, 9, 11, 12, 0, 0),
        "occurrence_id": candidate.occurrence_id,
        "metadata": {
            "extractor_version": candidate.extractor_version,
            "provider_version": candidate.provider_version,
            "document_id": candidate.document_id,
            "chunk_id": candidate.chunk_id,
            "occurrence_id": candidate.occurrence_id,
            "evidence_links": [evidence.to_dict() for evidence in candidate.evidence_links],
        },
    }


def _stored_evidence_row(
    evidence: EvidenceLink,
    *,
    document_id: str | None = DOC_ID,
    chunk_id: str | None = CHUNK_ID,
    owner_public_id: str | None = None,
    owner_id: str | None = None,
    occurrence_id: str | None = OCCURRENCE_ID,
    metadata_payload: dict[str, Any] | None | object = ...,
) -> dict[str, Any]:
    if metadata_payload is ...:
        metadata_payload = evidence.to_dict()
    metadata = {"evidence_link": metadata_payload} if metadata_payload is not None else {}
    return {
        "document_id": document_id,
        "chunk_id": chunk_id,
        "owner_type": evidence.owner_type.value,
        "owner_id": owner_id,
        "owner_public_id": owner_public_id if owner_public_id is not None else evidence.owner_id,
        "occurrence_id": occurrence_id,
        "metadata": metadata,
    }


class _CandidateConn:
    def __init__(self) -> None:
        self.lock_keys: list[str] = []
        self.candidate_metadata: dict[str, Any] | None = None
        self.candidate_evidence_ids: list[str] | None = None
        self.candidate_confidence: float | None = None
        self.merge_existing_arg: bool | None = None

    async def execute(self, query: str, *args: Any) -> str:
        if "pg_advisory_xact_lock" in query:
            self.lock_keys.append(str(args[0]))
        if "INSERT INTO rag_candidate_facts" in query:
            self.candidate_confidence = float(args[8])
            self.candidate_metadata = json.loads(args[18])
            self.candidate_evidence_ids = list(args[22])
            self.merge_existing_arg = bool(args[23])
        return "OK"

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        if "FROM rag_candidate_facts" in query:
            return None
        if "FROM rag_evidence_links" in query:
            if args[1] == "ev-a":
                return _stored_evidence_row(_evidence("ev-a", occurrence_id=OCCURRENCE_ID))
            return None
        if "FROM rag_chunk_occurrences" in query:
            return {"document_id": UUID(DOC_ID), "chunk_id": UUID(CHUNK_ID)}
        raise AssertionError(query)


class _ExistingCandidateConn(_CandidateConn):
    def __init__(self, *, confidence: float) -> None:
        super().__init__()
        self._confidence = confidence

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        if "FROM rag_candidate_facts" in query:
            return {
                "confidence": self._confidence,
                "metadata": {},
                "evidence_ids": [],
                "occurrence_id": None,
            }
        return await super().fetchrow(query, *args)


class _BoundPool:
    def __init__(self, conn: Any) -> None:
        self.conn = conn
        self.acquire_count = 0

    @asynccontextmanager
    async def acquire(self, **_kwargs: Any):
        self.acquire_count += 1
        yield self.conn


class _CanonicalConn:
    def __init__(self) -> None:
        self.relation_selects: list[tuple[Any, ...]] = []

    async def execute(self, *_args: Any) -> str:
        return "OK"

    async def fetchval(self, *_args: Any) -> bool:
        return False

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        if "FROM rag_chunk_occurrences" in query:
            return {"document_id": UUID(DOC_ID), "chunk_id": UUID(CHUNK_ID)}
        if "FROM rag_relations" not in query:
            return None
        self.relation_selects.append(args)
        return {
            "id": UUID(RELATION_ID),
            "tenant_id": TENANT,
            "relation_type": RelationType.RELATED_TO.value,
            "confidence": 0.7,
            "metadata": {
                "subject": "Acme",
                "predicate": "RELATED_TO",
                "object_value": "Atlas",
                "canonical_subject": "acme",
                "canonical_predicate": "RELATED_TO",
                "canonical_object": "atlas",
                "candidate_fact_ids": [FACT_ID],
                "evidence_links": [_evidence("ev-a", occurrence_id=OCCURRENCE_ID).to_dict()],
            },
            "created_at": datetime(2026, 9, 11, 12, 0, 0),
        }


class _CanonicalWriter:
    def __init__(self) -> None:
        self.created: list[Any] = []

    async def create_relation(self, relation: Any) -> Any:
        self.created.append(relation)
        return type("CreatedRelation", (), {"id": UUID(RELATION_ID)})()


class _Transaction:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_args: Any) -> None:
        return None


class _RecordingTransaction:
    def __init__(self, conn: Any | None = None) -> None:
        self.conn = conn
        self.committed = False
        self.rolled_back = False
        self.saw_relation_mutation = False

    async def __aenter__(self) -> None:
        if self.conn is not None:
            self.conn.in_transaction = True
            self.conn.current_transaction = self
        return None

    async def __aexit__(self, exc_type: Any, *_args: Any) -> None:
        if exc_type is None:
            self.committed = True
        else:
            self.rolled_back = True
        if self.conn is not None:
            self.conn.in_transaction = False
            self.conn.current_transaction = None


class _TransactionalCandidateConn(_CandidateConn):
    def __init__(self, *, readback_row: dict[str, Any] | None) -> None:
        super().__init__()
        self.readback_row = readback_row
        self.transactions: list[_RecordingTransaction] = []

    def transaction(self) -> _RecordingTransaction:
        transaction = _RecordingTransaction()
        self.transactions.append(transaction)
        return transaction

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        if "SELECT * FROM rag_candidate_facts" in query:
            return self.readback_row
        return await super().fetchrow(query, *args)


class _ExistingEvidenceConn(_TransactionalCandidateConn):
    def __init__(
        self,
        *,
        existing_evidence: dict[str, Any],
        readback_row: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(readback_row=readback_row)
        self.existing_evidence = existing_evidence
        self.evidence_exec_count = 0

    async def execute(self, query: str, *args: Any) -> str:
        if "INSERT INTO rag_evidence_links" in query:
            self.evidence_exec_count += 1
        return await super().execute(query, *args)

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        if "FROM rag_evidence_links" in query:
            return self.existing_evidence
        return await super().fetchrow(query, *args)


class _RawPoolConn(_CanonicalConn):
    def transaction(self) -> _Transaction:
        return _Transaction()


class _RawPool:
    def __init__(self, conn: _RawPoolConn) -> None:
        self.conn = conn
        self.acquire_count = 0

    @asynccontextmanager
    async def acquire(self, **_kwargs: Any):
        self.acquire_count += 1
        if self.acquire_count > 1:
            raise AssertionError("raw-pool upsert_canonical tried to acquire a second connection")
        yield self.conn


class _BindableCanonicalWriter(_CanonicalWriter):
    def __init__(self) -> None:
        super().__init__()
        self.bound_pools: list[Any] = []

    def bind_pool(self, pool: Any) -> _BindableCanonicalWriter:
        self.bound_pools.append(pool)
        return self


class _NoBindCanonicalWriter(_CanonicalWriter):
    pass


class _LifecycleConn(_CanonicalConn):
    def __init__(self) -> None:
        super().__init__()
        self.transactions: list[_RecordingTransaction] = []
        self.in_transaction = False
        self.current_transaction: _RecordingTransaction | None = None

    def transaction(self) -> _RecordingTransaction:
        transaction = _RecordingTransaction(self)
        self.transactions.append(transaction)
        return transaction

    async def execute(self, query: str, *_args: Any) -> str:
        if "UPDATE rag_candidate_facts" in query:
            raise RuntimeError("candidate lifecycle mark failed")
        return "OK"


class _LifecyclePool:
    def __init__(self, conn: _LifecycleConn) -> None:
        self.conn = conn
        self.acquire_count = 0

    @asynccontextmanager
    async def acquire(self, **_kwargs: Any):
        self.acquire_count += 1
        yield self.conn


class _LifecycleWriter:
    def __init__(self, events: list[tuple[str, str, str, bool]], pool: Any | None = None) -> None:
        self.events = events
        self.bound_pools: list[Any] = []
        self.pool = pool

    def bind_pool(self, pool: Any) -> _LifecycleWriter:
        self.bound_pools.append(pool)
        return _LifecycleWriter(self.events, pool)

    def _bound_connection(self) -> Any | None:
        return getattr(self.pool, "connection", None)

    def _in_bound_transaction(self) -> bool:
        return bool(getattr(self._bound_connection(), "in_transaction", False))

    def _mark_relation_mutation(self) -> None:
        current_transaction = getattr(self._bound_connection(), "current_transaction", None)
        if current_transaction is not None:
            current_transaction.saw_relation_mutation = True

    async def update_relation(self, relation_id: UUID, tenant_id: str, _patch: Any) -> object:
        self._mark_relation_mutation()
        self.events.append(("update", tenant_id, str(relation_id), self._in_bound_transaction()))
        return object()

    async def delete_relation(self, relation_id: UUID, tenant_id: str) -> bool:
        self._mark_relation_mutation()
        self.events.append(("delete", tenant_id, str(relation_id), self._in_bound_transaction()))
        return True


@pytest.mark.asyncio
async def test_candidate_metadata_uses_effective_existing_evidence_occurrence() -> None:
    conn = _CandidateConn()
    store = AsyncPostgresGraphFactStore(_BoundPool(conn))

    candidate = _candidate([_evidence("ev-a")])

    await store._put_candidate(conn, candidate, merge_existing=True)

    assert conn.candidate_metadata is not None
    [stored_link] = conn.candidate_metadata["evidence_links"]
    assert stored_link["evidence_id"] == "ev-a"
    assert stored_link["occurrence_id"] == OCCURRENCE_ID
    assert conn.candidate_evidence_ids == ["ev-a"]


@pytest.mark.asyncio
async def test_candidate_evidence_locks_are_acquired_in_deterministic_order() -> None:
    conn = _CandidateConn()
    store = AsyncPostgresGraphFactStore(_BoundPool(conn))

    candidate = _candidate([_evidence("ev-b"), _evidence("ev-a")])

    await store._put_candidate(conn, candidate, merge_existing=True)

    evidence_locks = [key for key in conn.lock_keys if key.startswith("graph-fact-evidence:")]
    assert evidence_locks == [
        f"graph-fact-evidence:{TENANT}:ev-a",
        f"graph-fact-evidence:{TENANT}:ev-b",
    ]


@pytest.mark.asyncio
async def test_save_candidate_confidence_is_not_merged_with_existing_row() -> None:
    conn = _ExistingCandidateConn(confidence=0.95)
    store = AsyncPostgresGraphFactStore(_BoundPool(conn))
    candidate = _candidate([_evidence("ev-a")])
    candidate.confidence = 0.2

    await store._put_candidate(conn, candidate, merge_existing=False)

    assert conn.candidate_confidence == 0.2
    assert conn.merge_existing_arg is False


@pytest.mark.asyncio
async def test_put_candidate_confidence_still_merges_with_existing_row() -> None:
    conn = _ExistingCandidateConn(confidence=0.95)
    store = AsyncPostgresGraphFactStore(_BoundPool(conn))
    candidate = _candidate([_evidence("ev-a")])
    candidate.confidence = 0.2

    await store._put_candidate(conn, candidate, merge_existing=True)

    assert conn.candidate_confidence == 0.95
    assert conn.merge_existing_arg is True


@pytest.mark.asyncio
async def test_public_put_candidate_rejects_conflicting_evidence_id_inside_transaction() -> None:
    incoming = _evidence("ev-a", occurrence_id=OCCURRENCE_ID)
    conn = _ExistingEvidenceConn(
        existing_evidence=_stored_evidence_row(
            replace(incoming, document_id="00000000-0000-0000-0000-000000000199")
        ),
        readback_row=_candidate_readback_row(_candidate([incoming])),
    )
    store = AsyncPostgresGraphFactStore(_BoundPool(conn))

    with pytest.raises(ValueError, match="conflicts with existing document_id"):
        await store.put_candidate(_candidate([incoming]))

    assert len(conn.transactions) == 1
    assert conn.transactions[0].rolled_back is True
    assert conn.transactions[0].committed is False
    assert conn.evidence_exec_count == 0
    assert conn.candidate_metadata is None


@pytest.mark.asyncio
async def test_existing_evidence_id_rejects_legacy_textual_document_rebind() -> None:
    original = replace(_evidence("ev-text"), document_id="doc-a", chunk_id="chunk-a")
    incoming = replace(original, document_id="doc-b", chunk_id="chunk-b")
    conn = _ExistingEvidenceConn(
        existing_evidence=_stored_evidence_row(
            original, document_id=None, chunk_id=None, occurrence_id=None
        ),
        readback_row=_candidate_readback_row(_candidate([incoming])),
    )
    store = AsyncPostgresGraphFactStore(_BoundPool(conn))

    with pytest.raises(ValueError, match="conflicts with existing document_id"):
        await store._put_candidate(conn, _candidate([incoming]), merge_existing=True)

    assert conn.evidence_exec_count == 0
    assert conn.candidate_metadata is None


@pytest.mark.asyncio
async def test_existing_evidence_id_rejects_owner_rebind_from_metadata() -> None:
    incoming = _evidence("ev-a", occurrence_id=OCCURRENCE_ID)
    conn = _ExistingEvidenceConn(
        existing_evidence=_stored_evidence_row(replace(incoming, owner_id="owner-other")),
        readback_row=_candidate_readback_row(_candidate([incoming])),
    )
    store = AsyncPostgresGraphFactStore(_BoundPool(conn))

    with pytest.raises(ValueError, match="conflicts with existing owner_id"):
        await store._put_candidate(conn, _candidate([incoming]), merge_existing=True)

    assert conn.evidence_exec_count == 0


@pytest.mark.asyncio
async def test_existing_evidence_id_rejects_explicit_occurrence_rebind() -> None:
    incoming = replace(_evidence("ev-a", occurrence_id="00000000-0000-0000-0000-000000000104"))
    conn = _ExistingEvidenceConn(
        existing_evidence=_stored_evidence_row(_evidence("ev-a", occurrence_id=OCCURRENCE_ID)),
        readback_row=_candidate_readback_row(_candidate([incoming])),
    )
    store = AsyncPostgresGraphFactStore(_BoundPool(conn))

    with pytest.raises(ValueError, match="conflicts with existing occurrence_id"):
        await store._put_candidate(conn, _candidate([incoming]), merge_existing=True)

    assert conn.evidence_exec_count == 0


@pytest.mark.parametrize("field_name", ["owner_id", "occurrence_id"])
@pytest.mark.asyncio
async def test_existing_evidence_rejects_conflicting_physical_and_public_identity(
    field_name: str,
) -> None:
    evidence = _evidence("ev-a", occurrence_id=OCCURRENCE_ID)
    row = _stored_evidence_row(evidence)
    row[field_name] = "00000000-0000-0000-0000-000000000199"
    if field_name == "occurrence_id":
        evidence = replace(evidence, occurrence_id=None)
    conn = _ExistingEvidenceConn(
        existing_evidence=row,
        readback_row=_candidate_readback_row(_candidate([evidence])),
    )
    store = AsyncPostgresGraphFactStore(_BoundPool(conn))
    with pytest.raises(ValueError, match=f"conflicts with existing {field_name}"):
        await store._put_candidate(conn, _candidate([evidence]), merge_existing=True)
    assert conn.evidence_exec_count == 0


@pytest.mark.asyncio
async def test_existing_evidence_id_keeps_proved_occurrence_when_incoming_omits_it() -> None:
    conn = _ExistingEvidenceConn(
        existing_evidence=_stored_evidence_row(_evidence("ev-a", occurrence_id=OCCURRENCE_ID)),
        readback_row=_candidate_readback_row(_candidate([_evidence("ev-a")])),
    )
    store = AsyncPostgresGraphFactStore(_BoundPool(conn))

    await store._put_candidate(conn, _candidate([_evidence("ev-a")]), merge_existing=True)

    assert conn.evidence_exec_count == 1
    assert conn.candidate_metadata is not None
    [stored_link] = conn.candidate_metadata["evidence_links"]
    assert stored_link["occurrence_id"] == OCCURRENCE_ID


@pytest.mark.asyncio
async def test_existing_evidence_id_allows_compatible_legacy_occurrence_upgrade() -> None:
    incoming = _evidence("ev-a", occurrence_id=OCCURRENCE_ID)
    conn = _ExistingEvidenceConn(
        existing_evidence=_stored_evidence_row(incoming, occurrence_id=None),
        readback_row=_candidate_readback_row(_candidate([incoming])),
    )
    store = AsyncPostgresGraphFactStore(_BoundPool(conn))

    await store._put_candidate(conn, _candidate([incoming]), merge_existing=True)

    assert conn.evidence_exec_count == 1
    assert conn.candidate_metadata is not None
    [stored_link] = conn.candidate_metadata["evidence_links"]
    assert stored_link["occurrence_id"] == OCCURRENCE_ID


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_field", ["document_id", "chunk_id"])
async def test_existing_evidence_id_rejects_unproven_legacy_occurrence_upgrade(
    missing_field: str,
) -> None:
    incoming = _evidence("ev-a", occurrence_id=OCCURRENCE_ID)
    stored = _stored_evidence_row(incoming, occurrence_id=None, metadata_payload=None)
    stored[missing_field] = None
    conn = _ExistingEvidenceConn(
        existing_evidence=stored,
        readback_row=_candidate_readback_row(_candidate([incoming])),
    )
    store = AsyncPostgresGraphFactStore(_BoundPool(conn))

    with pytest.raises(ValueError, match="without stored source identity"):
        await store._put_candidate(conn, _candidate([incoming]), merge_existing=True)

    assert conn.evidence_exec_count == 0


@pytest.mark.asyncio
async def test_legacy_occurrence_upgrade_uses_proven_physical_source_without_metadata() -> None:
    incoming = _evidence("ev-a", occurrence_id=OCCURRENCE_ID)
    conn = _ExistingEvidenceConn(
        existing_evidence=_stored_evidence_row(incoming, occurrence_id=None, metadata_payload=None),
        readback_row=_candidate_readback_row(_candidate([incoming])),
    )
    store = AsyncPostgresGraphFactStore(_BoundPool(conn))

    await store._put_candidate(conn, _candidate([incoming]), merge_existing=True)

    assert conn.evidence_exec_count == 1
    assert conn.candidate_metadata is not None
    assert conn.candidate_metadata["evidence_links"][0]["occurrence_id"] == OCCURRENCE_ID


@pytest.mark.asyncio
async def test_existing_evidence_id_allows_same_source_mutable_corrections() -> None:
    stored = _evidence("ev-a", occurrence_id=OCCURRENCE_ID)
    incoming = replace(
        stored,
        weight=0.42,
        span_offsets=SpanOffsets(page_start=2, page_end=2, char_start=8, char_end=12),
        provider="corrected-provider",
    )
    conn = _ExistingEvidenceConn(
        existing_evidence=_stored_evidence_row(stored),
        readback_row=_candidate_readback_row(_candidate([incoming])),
    )
    store = AsyncPostgresGraphFactStore(_BoundPool(conn))

    await store._put_candidate(conn, _candidate([incoming]), merge_existing=True)

    assert conn.evidence_exec_count == 1
    assert conn.candidate_metadata is not None
    [stored_link] = conn.candidate_metadata["evidence_links"]
    assert stored_link["provider"] == "corrected-provider"
    assert stored_link["span_offsets"]["char_start"] == 8
    assert stored_link["weight"] == 0.42


@pytest.mark.asyncio
async def test_public_put_candidate_missing_readback_rolls_back_tenant_transaction() -> None:
    conn = _TransactionalCandidateConn(readback_row=None)
    store = AsyncPostgresGraphFactStore(_BoundPool(conn))

    with pytest.raises(RuntimeError, match="candidate fact was not persisted"):
        await store.put_candidate(_candidate([_evidence("ev-a")]))

    assert len(conn.transactions) == 1
    assert conn.transactions[0].rolled_back is True
    assert conn.transactions[0].committed is False


@pytest.mark.asyncio
async def test_public_save_candidate_malformed_readback_rolls_back_tenant_transaction() -> None:
    conn = _TransactionalCandidateConn(readback_row={"fact_id": UUID(FACT_ID)})
    store = AsyncPostgresGraphFactStore(_BoundPool(conn))

    with pytest.raises(KeyError):
        await store.save_candidate(_candidate([_evidence("ev-a")]))

    assert len(conn.transactions) == 1
    assert conn.transactions[0].rolled_back is True
    assert conn.transactions[0].committed is False


@pytest.mark.asyncio
async def test_transaction_bound_upsert_canonical_reads_back_on_same_bound_connection() -> None:
    conn = _CanonicalConn()
    writer = _CanonicalWriter()
    store = AsyncPostgresGraphFactStore(
        ConnectionBoundPool(conn), canonical_writer=writer, transaction_bound=True
    )

    fact = CanonicalGraphFact(
        relation_id=RELATION_ID,
        tenant_id=TENANT,
        subject="Acme",
        predicate="RELATED_TO",
        object_value="Atlas",
        confidence=0.7,
        evidence_links=[_evidence("ev-a", occurrence_id=OCCURRENCE_ID)],
        candidate_fact_ids=[FACT_ID],
        valid_from=datetime(2026, 9, 11, 12, 0, 0),
    )

    stored = await store.upsert_canonical(fact)

    assert stored.relation_id == RELATION_ID
    assert stored.evidence_links[0].occurrence_id == OCCURRENCE_ID
    assert conn.relation_selects == [(TENANT, RELATION_ID)]


@pytest.mark.asyncio
async def test_raw_pool_upsert_canonical_uses_one_tenant_bound_transaction() -> None:
    conn = _RawPoolConn()
    pool = _RawPool(conn)
    writer = _BindableCanonicalWriter()
    store = AsyncPostgresGraphFactStore(pool, canonical_writer=writer)

    fact = CanonicalGraphFact(
        relation_id=RELATION_ID,
        tenant_id=TENANT,
        subject="Acme",
        predicate="RELATED_TO",
        object_value="Atlas",
        confidence=0.7,
        evidence_links=[_evidence("ev-a", occurrence_id=OCCURRENCE_ID)],
        candidate_fact_ids=[FACT_ID],
        valid_from=datetime(2026, 9, 11, 12, 0, 0),
    )

    stored = await store.upsert_canonical(fact)

    assert stored.relation_id == RELATION_ID
    assert pool.acquire_count == 1
    assert len(writer.bound_pools) == 1
    assert conn.relation_selects == [(TENANT, RELATION_ID)]


@pytest.mark.asyncio
async def test_bound_tenant_upsert_canonical_rejects_other_tenant_before_write() -> None:
    conn = _RawPoolConn()
    writer = _BindableCanonicalWriter()
    store = AsyncPostgresGraphFactStore(
        TenantScopedPool(_RawPool(conn), "tenant-a"), canonical_writer=writer
    )
    fact = CanonicalGraphFact(
        relation_id=RELATION_ID,
        tenant_id="tenant-b",
        subject="Acme",
        predicate="RELATED_TO",
        object_value="Atlas",
        confidence=0.7,
        evidence_links=[_evidence("ev-a", occurrence_id=OCCURRENCE_ID, tenant_id="tenant-b")],
        candidate_fact_ids=[FACT_ID],
        valid_from=datetime(2026, 9, 11, 12, 0, 0),
    )

    with pytest.raises(TenantScopeError):
        await store.upsert_canonical(fact)

    assert writer.created == []


@pytest.mark.asyncio
async def test_raw_pool_upsert_canonical_rejects_custom_writer_without_bind_pool_before_acquire() -> (
    None
):
    conn = _RawPoolConn()
    pool = _RawPool(conn)
    writer = _NoBindCanonicalWriter()
    store = AsyncPostgresGraphFactStore(pool, canonical_writer=writer)
    fact = CanonicalGraphFact(
        relation_id=RELATION_ID,
        tenant_id=TENANT,
        subject="Acme",
        predicate="RELATED_TO",
        object_value="Atlas",
        confidence=0.7,
        evidence_links=[_evidence("ev-a", occurrence_id=OCCURRENCE_ID)],
        candidate_fact_ids=[FACT_ID],
        valid_from=datetime(2026, 9, 11, 12, 0, 0),
    )

    with pytest.raises(TypeError, match="transactional canonical writer must implement bind_pool"):
        await store.upsert_canonical(fact)

    assert pool.acquire_count == 0
    assert writer.created == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method_name", "event_name"),
    [("invalidate_canonical_fact", "update"), ("delete_canonical_fact", "delete")],
)
async def test_public_canonical_lifecycle_rolls_back_when_candidate_mark_fails(
    method_name: str, event_name: str
) -> None:
    conn = _LifecycleConn()
    events: list[tuple[str, str, str, bool]] = []
    writer = _LifecycleWriter(events)
    store = AsyncPostgresGraphFactStore(
        TenantScopedPool(_LifecyclePool(conn), TENANT), canonical_writer=writer
    )

    with pytest.raises(RuntimeError, match="candidate lifecycle mark failed"):
        await getattr(store, method_name)(RELATION_ID, reason="bad source")

    assert events == [(event_name, TENANT, RELATION_ID, True)]
    assert any(
        transaction.saw_relation_mutation and transaction.rolled_back
        for transaction in conn.transactions
    )
    assert len(writer.bound_pools) == 1


@pytest.mark.asyncio
async def test_put_candidate_rejects_mixed_tenant_evidence_before_writes() -> None:
    conn = _CandidateConn()
    store = AsyncPostgresGraphFactStore(_BoundPool(conn))
    candidate = _candidate([_evidence("ev-b", tenant_id="tenant-b")])

    with pytest.raises(ValueError, match="candidate.evidence_links contains evidence for tenant"):
        await store._put_candidate(conn, candidate, merge_existing=True)

    assert conn.lock_keys == []
    assert conn.candidate_metadata is None
    assert conn.candidate_evidence_ids is None


@pytest.mark.asyncio
async def test_public_put_candidate_rejects_mixed_tenant_evidence_before_pool_acquire() -> None:
    conn = _CandidateConn()
    pool = _BoundPool(conn)
    store = AsyncPostgresGraphFactStore(pool)
    candidate = _candidate([_evidence("ev-b", tenant_id="tenant-b")])

    with pytest.raises(ValueError, match="candidate.evidence_links contains evidence for tenant"):
        await store.put_candidate(candidate)

    assert pool.acquire_count == 0
    assert conn.lock_keys == []


@pytest.mark.asyncio
async def test_upsert_canonical_rejects_mixed_tenant_evidence_before_pool_or_writer_io() -> None:
    conn = _RawPoolConn()
    pool = _RawPool(conn)
    writer = _BindableCanonicalWriter()
    store = AsyncPostgresGraphFactStore(pool, canonical_writer=writer)
    fact = CanonicalGraphFact(
        relation_id=RELATION_ID,
        tenant_id=TENANT,
        subject="Acme",
        predicate="RELATED_TO",
        object_value="Atlas",
        confidence=0.7,
        evidence_links=[_evidence("ev-b", tenant_id="tenant-b")],
        candidate_fact_ids=[FACT_ID],
        valid_from=datetime(2026, 9, 11, 12, 0, 0),
    )

    with pytest.raises(ValueError, match="canonical_fact.evidence_links contains evidence"):
        await store.upsert_canonical(fact)

    assert pool.acquire_count == 0
    assert writer.created == []
    assert writer.bound_pools == []
