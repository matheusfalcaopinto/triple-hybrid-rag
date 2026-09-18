from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any, cast
from uuid import UUID, uuid4

import pytest

from triple_hybrid_rag.graph.puppygraph import (
    PostgresCanonicalGraphWriter,
    PuppyGraphError,
    _relation_payload_with_existing_metadata,
    _relation_to_payload,
)
from triple_hybrid_rag.types import Relation, RelationType

DOC_ID = UUID("11111111-1111-4111-8111-111111111111")
OTHER_DOC_ID = UUID("11111111-1111-4111-8111-111111111112")
PARENT_ID = UUID("99999999-9999-4999-8999-999999999999")
CHILD_ID = UUID("22222222-2222-4222-8222-222222222222")
SHARED_CHILD_DOC_ID = UUID("44444444-4444-4444-8444-444444444444")
OCC_ID = UUID("33333333-3333-4333-8333-333333333333")


def _relation(**kwargs: Any) -> Relation:
    return Relation(
        id=UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"),
        tenant_id="tenant-a",
        relation_type=RelationType.REFERENCES,
        subject_entity_id=UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"),
        object_entity_id=UUID("cccccccc-cccc-4ccc-8ccc-cccccccccccc"),
        **kwargs,
    )


def test_relation_payload_accepts_top_level_document_id_as_provenance_source() -> None:
    payload = _relation_to_payload(_relation(document_id=DOC_ID), "tenant-a")

    assert payload["document_id"] == str(DOC_ID)
    assert payload["metadata"]["document_id"] == str(DOC_ID)
    assert payload["metadata"].get("chunk_id") is None


@pytest.mark.parametrize(
    "metadata",
    [
        {"source": True},
        {"document_id": {}},
        {"chunk_id": []},
        {"occurrence_id": False},
        {"evidence_ids": True},
        {"evidence_ids": ["ev-a", {}]},
        {"source": False},
    ],
)
def test_relation_payload_rejects_malformed_provenance_handles(
    metadata: dict[str, Any],
) -> None:
    with pytest.raises(PuppyGraphError, match="malformed relation provenance"):
        _relation_to_payload(_relation(metadata=metadata), "tenant-a")


def test_relation_payload_rejects_freeform_source_as_only_provenance() -> None:
    with pytest.raises(PuppyGraphError, match="relation requires provenance metadata"):
        _relation_to_payload(_relation(metadata={"source": "caller text"}), "tenant-a")


def test_relation_payload_rejects_conflicting_top_level_and_metadata_document_id() -> None:
    with pytest.raises(PuppyGraphError, match="conflicting relation provenance document_id"):
        _relation_to_payload(
            _relation(document_id=DOC_ID, metadata={"document_id": str(uuid4())}),
            "tenant-a",
        )


def test_relation_payload_rejects_conflicting_top_level_and_metadata_source_parent_id() -> None:
    with pytest.raises(PuppyGraphError, match="conflicting relation provenance source_parent_id"):
        _relation_to_payload(
            _relation(source_parent_id=CHILD_ID, metadata={"source_parent_id": str(uuid4())}),
            "tenant-a",
        )


def test_relation_payload_preserves_occurrence_and_disputed_metadata_without_fabricating_child() -> (
    None
):
    payload = _relation_to_payload(
        _relation(
            document_id=DOC_ID,
            source_parent_id=PARENT_ID,
            metadata={
                "occurrence_id": str(OCC_ID),
                "evidence_ids": ["ev-a", "ev-b"],
                "invalidated": True,
                "disputed": True,
                "resolution": "both_preserved",
            },
        ),
        "tenant-a",
    )

    assert payload["document_id"] == str(DOC_ID)
    assert payload["source_parent_id"] == str(PARENT_ID)
    assert payload["metadata"]["document_id"] == str(DOC_ID)
    assert payload["metadata"]["source_parent_id"] == str(PARENT_ID)
    assert payload["metadata"]["occurrence_id"] == str(OCC_ID)
    assert payload["metadata"]["evidence_ids"] == ["ev-a", "ev-b"]
    assert payload["metadata"]["invalidated"] is True
    assert payload["metadata"]["disputed"] is True
    assert "chunk_id" not in payload["metadata"]


@pytest.mark.parametrize(
    "link_patch, message",
    [
        ({"tenant_id": "tenant-b"}, "tenant mismatch"),
        ({"owner_type": "chunk"}, "owner_type"),
        ({"owner_id": "other-relation"}, "owner mismatch"),
    ],
)
def test_relation_payload_validates_declared_evidence_link_scope(
    link_patch: dict[str, Any], message: str
) -> None:
    link = {
        "evidence_id": "ev-a",
        "tenant_id": "tenant-a",
        "owner_type": "relation",
        "owner_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        "document_id": str(DOC_ID),
        "chunk_id": str(CHILD_ID),
    }
    link.update(link_patch)

    with pytest.raises(PuppyGraphError, match=message):
        _relation_to_payload(_relation(metadata={"evidence_links": [link]}), "tenant-a")


class _AcquireForbiddenPool:
    def acquire(self) -> Any:  # pragma: no cover - should never be reached
        raise AssertionError("metadata validation must run before acquiring a DB connection")


@pytest.mark.asyncio
async def test_update_relation_rejects_malformed_metadata_before_database_access() -> None:
    writer = PostgresCanonicalGraphWriter(_AcquireForbiddenPool())

    with pytest.raises(PuppyGraphError, match="malformed relation provenance evidence_ids"):
        await writer.update_relation(
            UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"),
            "tenant-a",
            {"metadata": {"evidence_ids": ["ev-a", {}]}},
        )


SOURCE_EVIDENCE_ID = "source-ev-a"
CANDIDATE_FACT_ID = UUID("dddddddd-dddd-4ddd-8ddd-dddddddddddd")
NO_EXISTING = object()
NO_EVIDENCE_ROW = object()
NEW_EVIDENCE_ROW = object()


def _source_link(**overrides: Any) -> dict[str, Any]:
    link = {
        "evidence_id": SOURCE_EVIDENCE_ID,
        "tenant_id": "tenant-a",
        "owner_type": "relation",
        "owner_id": "original-candidate-owner",
        "document_id": str(DOC_ID),
        "chunk_id": str(CHILD_ID),
        "occurrence_id": str(OCC_ID),
    }
    link.update(overrides)
    return link


def _relation_link(**overrides: Any) -> dict[str, Any]:
    link = {
        "evidence_id": "canonical-association",
        "tenant_id": "tenant-a",
        "owner_type": "relation",
        "owner_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        "document_id": str(DOC_ID),
        "chunk_id": str(CHILD_ID),
        "citation_label": "Canonical evidence",
    }
    link.update(overrides)
    return link


def _typed_relation_link(**overrides: Any) -> dict[str, Any]:
    link = _relation_link(
        span_offsets={"page_start": 1, "page_end": 1, "char_start": 0, "char_end": 10},
        weight=0.0,
        extractor_id="extractor-a",
        model_id="model-a",
        provider="provider-a",
        provider_version="v1",
        created_at=datetime(2026, 1, 2, tzinfo=UTC).isoformat(),
        metadata={"source": "caller", "custom": "kept"},
    )
    link.update(overrides)
    return link


def _promotion_metadata(**overrides: Any) -> dict[str, Any]:
    metadata = {
        "candidate_fact_ids": [str(CANDIDATE_FACT_ID)],
        "evidence_links": [_relation_link()],
        "source_evidence_links": [_source_link()],
    }
    metadata.update(overrides)
    return metadata


class _PostgresConn:
    def __init__(
        self,
        *,
        bridge: bool = True,
        source_link: dict[str, Any] | None = None,
        evidence_row: dict[str, Any] | object | None = None,
        existing_row: dict[str, Any] | object | None = NO_EXISTING,
        source_owner_public_id: str | None = None,
        child_document_id: UUID = DOC_ID,
        child_parent_id: UUID = PARENT_ID,
        occurrence_document_id: UUID = DOC_ID,
        occurrence_parent_id: UUID = PARENT_ID,
    ) -> None:
        self.bridge = bridge
        self.source_link = source_link if source_link is not None else _source_link()
        self.evidence_row = evidence_row
        self.existing_row = existing_row
        self.source_owner_public_id = source_owner_public_id
        self.child_document_id = child_document_id
        self.child_parent_id = child_parent_id
        self.occurrence_document_id = occurrence_document_id
        self.occurrence_parent_id = occurrence_parent_id
        self.fetch_queries: list[str] = []
        self.fetchrow_queries: list[str] = []
        self.fetchval_queries: list[str] = []
        self.execute_queries: list[str] = []
        self.operations: list[str] = []
        self.materialized_evidence: dict[str, dict[str, Any]] = {}
        self.inserted_relation: dict[str, Any] | None = None
        self.inserted_document_id: str | None = None
        self.updated_metadata: dict[str, Any] | None = None

    def transaction(self) -> Any:
        conn = self

        @asynccontextmanager
        async def _tx():
            materialized = dict(conn.materialized_evidence)
            inserted_relation = conn.inserted_relation
            inserted_document_id = conn.inserted_document_id
            updated_metadata = conn.updated_metadata
            try:
                yield
            except Exception:
                conn.materialized_evidence = materialized
                conn.inserted_relation = inserted_relation
                conn.inserted_document_id = inserted_document_id
                conn.updated_metadata = updated_metadata
                raise

        return _tx()

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.fetch_queries.append(query)
        if "FROM rag_candidate_facts cf" in query:
            self.operations.append("source_bridge_fetch")
        if "FROM rag_candidate_facts cf" not in query:
            raise AssertionError(query)
        assert "cf.deleted_at IS NULL" in query
        if not self.bridge:
            return []
        stale = {
            "fact_id": str(UUID("eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee")),
            "candidate_metadata": {"evidence_links": [_source_link(owner_id="different-owner")]},
            "document_id": str(DOC_ID),
            "chunk_id": str(CHILD_ID),
            "occurrence_id": str(OCC_ID),
        }
        current = {
            "fact_id": str(CANDIDATE_FACT_ID),
            "candidate_metadata": {"evidence_links": [self.source_link]},
            "document_id": str(DOC_ID),
            "chunk_id": str(CHILD_ID),
            "occurrence_id": str(self.source_link.get("occurrence_id"))
            if self.source_link.get("occurrence_id")
            else None,
            "owner_type": self.source_link.get("owner_type"),
            "owner_id": "00000000-0000-4000-8000-000000000001",
            "owner_public_id": (
                self.source_owner_public_id
                if self.source_owner_public_id is not None
                else self.source_link.get("owner_id")
            ),
        }
        return [stale, current]

    async def fetchval(self, query: str, *args: Any) -> bool:
        self.fetchval_queries.append(query)
        if "FROM pg_roles" in query:
            return False
        return True

    async def execute(self, query: str, *args: Any) -> str:
        self.execute_queries.append(query)
        if "pg_advisory_xact_lock" in query:
            self.operations.append(f"advisory:{args[0]}")
        if "INSERT INTO rag_evidence_links" in query:
            self.operations.append("evidence_insert")
            self.materialized_evidence[str(args[12])] = {
                "owner_type": str(args[7]),
                "owner_id": str(args[8]),
                "owner_public_id": str(args[13]),
                "document_id": str(args[2]) if args[2] is not None else None,
                "chunk_id": str(args[3]) if args[3] is not None else None,
                "occurrence_id": str(args[23]) if args[23] is not None else None,
                "weight": args[18],
                "metadata": json.loads(args[24]),
                "created_at": args[25].isoformat()
                if hasattr(args[25], "isoformat")
                else str(args[25]),
            }
        return "OK"

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        self.fetchrow_queries.append(query)
        if "FROM rag_candidate_facts cf" in query:
            if not self.bridge:
                return None
            return {
                "fact_id": str(CANDIDATE_FACT_ID),
                "candidate_metadata": {"evidence_links": [self.source_link]},
                "document_id": str(DOC_ID),
                "chunk_id": str(CHILD_ID),
                "occurrence_id": str(OCC_ID),
            }
        if "FROM rag_parent_chunks" in query:
            return {"document_id": str(DOC_ID)}
        if "FROM rag_child_chunks" in query:
            return {
                "parent_id": str(self.child_parent_id),
                "document_id": str(self.child_document_id),
            }
        if "FROM rag_chunk_occurrences" in query:
            return {
                "document_id": str(self.occurrence_document_id),
                "parent_id": str(self.occurrence_parent_id),
                "chunk_id": str(CHILD_ID),
            }
        if "FROM rag_evidence_links" in query:
            self.operations.append("evidence_row_fetch")
            evidence_id = str(args[1]) if len(args) > 1 else ""
            if self.evidence_row is NO_EVIDENCE_ROW:
                return None
            if self.evidence_row is NEW_EVIDENCE_ROW:
                return self.materialized_evidence.get(evidence_id)
            if isinstance(self.evidence_row, dict):
                return self.evidence_row
            return self.materialized_evidence.get(evidence_id) or {
                "owner_type": "relation",
                "owner_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                "owner_public_id": "canonical-association",
                "document_id": str(DOC_ID),
                "chunk_id": str(CHILD_ID),
                "occurrence_id": None,
                "metadata": {},
            }
        if "FROM rag_relations" in query and "FOR UPDATE" in query:
            self.operations.append("relation_for_update")
            if self.existing_row is NO_EXISTING:
                return None
            return cast(dict[str, Any], self.existing_row)
        if "INSERT INTO rag_relations" in query:
            self.operations.append("relation_insert")
            if self.existing_row is not NO_EXISTING:
                return None
            self.inserted_relation = {"metadata": json.loads(args[8])}
            self.inserted_document_id = args[2]
            assert "ON CONFLICT (id) DO NOTHING" in query
            return _relation_row(metadata=args[8], document_id=args[2], source_parent_id=args[7])
        if "UPDATE rag_relations" in query:
            self.operations.append("relation_update")
            metadata_arg = args[6]
            self.updated_metadata = json.loads(metadata_arg)
            return _relation_row(
                metadata=metadata_arg, document_id=args[4], source_parent_id=args[5]
            )
        return None


def _relation_row(
    *,
    metadata: Any,
    document_id: UUID | str | None = DOC_ID,
    source_parent_id: UUID | str | None = None,
) -> dict[str, Any]:
    return {
        "id": UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"),
        "tenant_id": "tenant-a",
        "document_id": document_id,
        "relation_type": RelationType.REFERENCES.value,
        "subject_entity_id": UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"),
        "object_entity_id": UUID("cccccccc-cccc-4ccc-8ccc-cccccccccccc"),
        "confidence": 0.8,
        "source_parent_id": source_parent_id,
        "metadata": metadata,
    }


class _EvidenceLockUnavailableConn(_PostgresConn):
    async def execute(self, query: str, *args: Any) -> str:
        if "pg_advisory_xact_lock" in query:
            self.execute_queries.append(query)
            self.operations.append(f"advisory:{args[0]}")
            raise RuntimeError("LockNotAvailable: simulated evidence advisory contention")
        return await super().execute(query, *args)


class _PostgresPool:
    def __init__(self, conn: _PostgresConn) -> None:
        self.conn = conn

    @asynccontextmanager
    async def acquire(self, **_kwargs: Any):
        yield self.conn


class _NoopEventStore:
    async def append_event(self, _event: Any) -> None:
        return None


class _NoopRepository:
    async def put_records(self, _records: Any) -> None:
        return None


class _NoopInvestigationQueue:
    async def enqueue_topic(self, _topic: Any, *, now: Any) -> None:
        return None


def _writer(conn: _PostgresConn) -> PostgresCanonicalGraphWriter:
    return PostgresCanonicalGraphWriter(
        _PostgresPool(conn),
        event_store=_NoopEventStore(),
        cascade_repository=_NoopRepository(),
        investigation_queue=_NoopInvestigationQueue(),
    )


@pytest.mark.asyncio
async def test_create_relation_accepts_source_evidence_only_with_persisted_candidate_bridge() -> (
    None
):
    conn = _PostgresConn()
    writer = _writer(conn)

    relation = await writer.create_relation(
        _relation(document_id=DOC_ID, metadata=_promotion_metadata())
    )

    assert relation is not None
    assert conn.inserted_relation is not None
    assert conn.inserted_relation["metadata"]["source_evidence_links"] == [_source_link()]
    assert all("INSERT INTO rag_evidence_links" not in query for query in conn.execute_queries)
    assert "provider" not in conn.inserted_relation["metadata"]["evidence_links"][0]
    assert any("FROM rag_candidate_facts cf" in query for query in conn.fetch_queries)


@pytest.mark.asyncio
async def test_create_relation_rejects_source_evidence_without_persisted_candidate_bridge() -> None:
    conn = _PostgresConn(bridge=False)
    writer = _writer(conn)

    with pytest.raises(PuppyGraphError, match="persisted candidate bridge"):
        await writer.create_relation(_relation(document_id=DOC_ID, metadata=_promotion_metadata()))

    assert conn.inserted_relation is None
    assert all("INSERT INTO rag_evidence_links" not in query for query in conn.execute_queries)


def test_source_evidence_links_cannot_supply_provenance_for_non_promotion_callers() -> None:
    with pytest.raises(PuppyGraphError, match="relation requires provenance metadata"):
        _relation_to_payload(
            _relation(
                metadata={
                    "candidate_fact_ids": [str(CANDIDATE_FACT_ID)],
                    "source_evidence_links": [_source_link()],
                }
            ),
            "tenant-a",
        )


@pytest.mark.asyncio
async def test_update_relation_validates_source_bridge_before_existing_row_lock() -> None:
    conn = _PostgresConn(
        existing_row=_relation_row(
            metadata={"evidence_links": [_relation_link()]}, source_parent_id=PARENT_ID
        )
    )
    writer = _writer(conn)

    updated = await writer.update_relation(
        UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"),
        "tenant-a",
        {"metadata": _promotion_metadata()},
    )

    assert updated is not None
    assert conn.updated_metadata is not None
    assert conn.updated_metadata["source_evidence_links"] == [_source_link()]
    assert conn.operations.index("source_bridge_fetch") < conn.operations.index(
        "relation_for_update"
    )


@pytest.mark.asyncio
async def test_create_relation_materializes_incoming_evidence_before_conflict_row_lock() -> None:
    conn = _PostgresConn(
        evidence_row=NEW_EVIDENCE_ROW,
        existing_row=_relation_row(metadata={"evidence_links": [_relation_link()]}),
    )
    writer = _writer(conn)

    relation = await writer.create_relation(
        _relation(metadata={"evidence_links": [_typed_relation_link()]})
    )

    assert relation is not None
    assert any(op.startswith("advisory:graph-fact-evidence") for op in conn.operations)
    advisory_index = next(
        index for index, op in enumerate(conn.operations) if op.startswith("advisory:")
    )
    assert advisory_index < conn.operations.index("relation_for_update")
    assert conn.operations.index("evidence_insert") < conn.operations.index("relation_for_update")


@pytest.mark.asyncio
async def test_update_relation_rolls_back_when_incoming_evidence_lock_is_unavailable() -> None:
    conn = _EvidenceLockUnavailableConn(
        evidence_row=NEW_EVIDENCE_ROW,
        existing_row=_relation_row(metadata={"review_note": "existing"}),
    )
    writer = _writer(conn)

    with pytest.raises(PuppyGraphError, match="failed to materialize relation evidence links"):
        await writer.update_relation(
            UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"),
            "tenant-a",
            {"metadata": {"evidence_links": [_typed_relation_link()]}},
        )

    assert "relation_update" not in conn.operations
    assert conn.updated_metadata is None
    assert "canonical-association" not in conn.materialized_evidence


@pytest.mark.asyncio
async def test_update_relation_does_not_lock_inherited_unchanged_evidence() -> None:
    conn = _PostgresConn(
        existing_row=_relation_row(
            metadata={"evidence_links": [_relation_link()]}, source_parent_id=PARENT_ID
        )
    )
    writer = _writer(conn)

    updated = await writer.update_relation(
        UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"),
        "tenant-a",
        {"metadata": {"review_note": "kept"}},
    )

    assert updated is not None
    assert conn.updated_metadata is not None
    assert conn.updated_metadata["evidence_links"] == [_relation_link()]
    assert "review_note" in conn.updated_metadata
    assert all(not op.startswith("advisory:") for op in conn.operations)


@pytest.mark.asyncio
async def test_incomplete_relation_evidence_requires_persisted_association_without_fabrication() -> (
    None
):
    conn = _PostgresConn(evidence_row=NO_EVIDENCE_ROW)
    writer = _writer(conn)

    with pytest.raises(PuppyGraphError, match="missing persisted association"):
        await writer.create_relation(_relation(metadata={"evidence_links": [_relation_link()]}))

    assert conn.inserted_relation is None
    assert all("INSERT INTO rag_evidence_links" not in query for query in conn.execute_queries)


@pytest.mark.asyncio
async def test_direct_textual_relation_evidence_requires_prior_persisted_identity() -> None:
    conn = _PostgresConn(evidence_row=NEW_EVIDENCE_ROW)
    writer = _writer(conn)

    with pytest.raises(PuppyGraphError, match="textual identity requires persisted association"):
        await writer.create_relation(
            _relation(
                metadata={
                    "evidence_links": [
                        _typed_relation_link(
                            document_id="invented-doc",
                            chunk_id="invented-chunk",
                            occurrence_id=None,
                        )
                    ]
                }
            )
        )

    assert conn.inserted_relation is None
    assert all("INSERT INTO rag_evidence_links" not in query for query in conn.execute_queries)


@pytest.mark.asyncio
async def test_direct_uuid_relation_evidence_can_materialize_new_valid_association() -> None:
    conn = _PostgresConn(evidence_row=NEW_EVIDENCE_ROW)
    writer = _writer(conn)

    relation = await writer.create_relation(
        _relation(metadata={"evidence_links": [_typed_relation_link()]})
    )

    assert relation is not None
    assert conn.materialized_evidence["canonical-association"]["document_id"] == str(DOC_ID)
    assert conn.materialized_evidence["canonical-association"]["chunk_id"] == str(CHILD_ID)


@pytest.mark.asyncio
async def test_mixed_uuid_document_textual_chunk_requires_prior_persisted_identity() -> None:
    conn = _PostgresConn(evidence_row=NEW_EVIDENCE_ROW)
    writer = _writer(conn)

    with pytest.raises(PuppyGraphError, match="textual identity requires persisted association"):
        await writer.create_relation(
            _relation(
                metadata={
                    "evidence_links": [
                        _typed_relation_link(document_id=str(DOC_ID), chunk_id="invented-chunk")
                    ]
                }
            )
        )

    assert conn.inserted_relation is None
    assert all("INSERT INTO rag_evidence_links" not in query for query in conn.execute_queries)


@pytest.mark.asyncio
async def test_textual_relation_evidence_with_prior_persisted_payload_is_accepted() -> None:
    persisted = _typed_relation_link(
        document_id="legacy-doc",
        chunk_id="legacy-chunk",
        occurrence_id=None,
        provider="legacy-provider",
    )
    conn = _PostgresConn(
        evidence_row={
            "owner_type": "relation",
            "owner_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            "owner_public_id": "canonical-association",
            "document_id": None,
            "chunk_id": None,
            "occurrence_id": None,
            "metadata": {"evidence_link": persisted},
        }
    )
    writer = _writer(conn)

    relation = await writer.create_relation(
        _relation(
            metadata={
                "evidence_links": [
                    _relation_link(document_id="legacy-doc", chunk_id="legacy-chunk")
                ]
            }
        )
    )

    assert relation is not None
    assert conn.inserted_relation is not None
    assert conn.inserted_relation["metadata"]["evidence_links"][0]["provider"] == (
        "legacy-provider"
    )
    assert all("INSERT INTO rag_evidence_links" not in query for query in conn.execute_queries)


@pytest.mark.asyncio
async def test_create_relation_materializes_direct_relation_evidence_for_wiki_export() -> None:
    conn = _PostgresConn(evidence_row=NEW_EVIDENCE_ROW)
    writer = _writer(conn)

    relation = await writer.create_relation(
        _relation(metadata={"evidence_links": [_typed_relation_link()]})
    )

    assert relation is not None
    assert conn.inserted_document_id is None
    materialized = conn.materialized_evidence["canonical-association"]
    assert materialized["owner_type"] == "relation"
    assert materialized["owner_id"] == "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    assert materialized["owner_public_id"] == "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    assert materialized["document_id"] == str(DOC_ID)
    assert materialized["chunk_id"] == str(CHILD_ID)
    assert materialized["occurrence_id"] is None
    assert conn.inserted_relation is not None
    assert conn.inserted_relation["metadata"]["evidence_links"][0]["provider"] == "provider-a"


@pytest.mark.asyncio
async def test_relation_evidence_link_rejects_child_document_mismatch() -> None:
    conn = _PostgresConn()
    writer = _writer(conn)

    with pytest.raises(PuppyGraphError, match="chunk document mismatch"):
        await writer.create_relation(
            _relation(
                metadata={"evidence_links": [_typed_relation_link(document_id=str(OTHER_DOC_ID))]}
            )
        )

    assert "canonical-association" not in conn.materialized_evidence


@pytest.mark.asyncio
async def test_source_bridge_rejects_physical_owner_public_id_mismatch() -> None:
    conn = _PostgresConn(source_owner_public_id="different-owner")
    writer = _writer(conn)

    with pytest.raises(PuppyGraphError, match="matching persisted candidate metadata"):
        await writer.create_relation(_relation(document_id=DOC_ID, metadata=_promotion_metadata()))

    assert all("INSERT INTO rag_evidence_links" not in query for query in conn.execute_queries)


@pytest.mark.asyncio
async def test_source_bridge_rejects_stored_link_with_missing_owner_identity() -> None:
    conn = _PostgresConn(source_link=_source_link(owner_id=""))
    writer = _writer(conn)

    with pytest.raises(PuppyGraphError, match="matching persisted candidate metadata"):
        await writer.create_relation(_relation(document_id=DOC_ID, metadata=_promotion_metadata()))

    assert all("INSERT INTO rag_evidence_links" not in query for query in conn.execute_queries)


@pytest.mark.asyncio
async def test_update_relation_validates_merged_existing_physical_references() -> None:
    conn = _PostgresConn(
        existing_row=_relation_row(
            metadata={"document_id": str(DOC_ID), "evidence_links": [_relation_link()]},
            document_id=DOC_ID,
            source_parent_id=PARENT_ID,
        )
    )
    writer = _writer(conn)

    updated = await writer.update_relation(
        UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"),
        "tenant-a",
        {"metadata": {"chunk_id": str(CHILD_ID)}},
    )

    assert updated is not None
    assert conn.updated_metadata is not None
    assert conn.updated_metadata["source_parent_id"] == str(PARENT_ID)
    assert conn.updated_metadata["chunk_id"] == str(CHILD_ID)


def test_relation_payload_rejects_false_and_zero_physical_ids() -> None:
    with pytest.raises(PuppyGraphError, match="malformed relation provenance document_id"):
        _relation_to_payload(_relation(document_id=False), "tenant-a")  # type: ignore[arg-type]
    with pytest.raises(PuppyGraphError, match="malformed relation provenance source_parent_id"):
        _relation_to_payload(_relation(source_parent_id=0), "tenant-a")  # type: ignore[arg-type]


def test_create_conflict_merge_preserves_existing_physical_ids_when_omitted() -> None:
    payload = _relation_to_payload(
        _relation(metadata={"evidence_links": [_relation_link()], "review_note": "incoming"}),
        "tenant-a",
    )
    merged = _relation_payload_with_existing_metadata(
        payload,
        _relation_row(
            metadata={"evidence_links": [_relation_link()]},
            document_id=DOC_ID,
            source_parent_id=PARENT_ID,
        ),
    )

    assert merged["document_id"] == str(DOC_ID)
    assert merged["source_parent_id"] == str(PARENT_ID)
    assert merged["metadata"]["document_id"] == str(DOC_ID)
    assert merged["metadata"]["source_parent_id"] == str(PARENT_ID)
    assert merged["metadata"]["review_note"] == "incoming"


def test_create_conflict_merge_clears_physical_ids_for_verified_multidoc() -> None:
    payload = _relation_to_payload(
        _relation(
            metadata={
                "evidence_links": [
                    _relation_link(
                        evidence_id="incoming",
                        document_id=str(OTHER_DOC_ID),
                        chunk_id=None,
                    )
                ]
            }
        ),
        "tenant-a",
    )
    merged = _relation_payload_with_existing_metadata(
        payload,
        _relation_row(
            metadata={"evidence_links": [_relation_link(evidence_id="existing")]},
            document_id=DOC_ID,
            source_parent_id=PARENT_ID,
        ),
    )

    assert merged["document_id"] is None
    assert merged["source_parent_id"] is None
    assert "document_id" not in merged["metadata"]
    assert "source_parent_id" not in merged["metadata"]
    assert [link["evidence_id"] for link in merged["metadata"]["evidence_links"]] == [
        "existing",
        "incoming",
    ]


@pytest.mark.asyncio
async def test_relation_evidence_occurrence_can_prove_shared_chunk_document() -> None:
    conn = _PostgresConn(evidence_row=NEW_EVIDENCE_ROW, child_document_id=SHARED_CHILD_DOC_ID)
    writer = _writer(conn)

    relation = await writer.create_relation(
        _relation(
            metadata={
                "evidence_links": [
                    _typed_relation_link(occurrence_id=str(OCC_ID), document_id=str(DOC_ID))
                ],
            }
        )
    )

    assert relation is not None
    assert conn.materialized_evidence["canonical-association"]["occurrence_id"] == str(OCC_ID)


@pytest.mark.asyncio
async def test_source_bridge_allows_legacy_null_occurrence_when_both_sides_null() -> None:
    conn = _PostgresConn(source_link=_source_link(occurrence_id=None))
    writer = _writer(conn)

    relation = await writer.create_relation(
        _relation(
            document_id=DOC_ID,
            metadata=_promotion_metadata(source_evidence_links=[_source_link(occurrence_id=None)]),
        )
    )

    assert relation is not None


@pytest.mark.asyncio
async def test_typed_relation_evidence_propagates_retained_occurrence_to_metadata() -> None:
    persisted = _typed_relation_link(occurrence_id=str(OCC_ID))
    conn = _PostgresConn(
        evidence_row={
            "owner_type": "relation",
            "owner_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            "owner_public_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            "document_id": str(DOC_ID),
            "chunk_id": str(CHILD_ID),
            "occurrence_id": str(OCC_ID),
            "metadata": {"evidence_link": persisted},
        }
    )
    writer = _writer(conn)

    relation = await writer.create_relation(
        _relation(metadata={"evidence_links": [_typed_relation_link(occurrence_id=None)]})
    )

    assert relation is not None
    assert conn.inserted_relation is not None
    assert conn.inserted_relation["metadata"]["evidence_links"][0]["occurrence_id"] == str(OCC_ID)


@pytest.mark.asyncio
async def test_typed_relation_evidence_preserves_zero_weight_metadata_and_created_at() -> None:
    conn = _PostgresConn(evidence_row=NEW_EVIDENCE_ROW)
    writer = _writer(conn)

    relation = await writer.create_relation(
        _relation(metadata={"evidence_links": [_typed_relation_link()]})
    )

    assert relation is not None
    assert conn.materialized_evidence["canonical-association"]["weight"] == 0.0
    assert conn.materialized_evidence["canonical-association"]["metadata"]["source"] == "caller"
    assert conn.materialized_evidence["canonical-association"]["created_at"].startswith(
        "2026-01-02"
    )


@pytest.mark.asyncio
async def test_create_relation_conflict_validates_merged_payload_before_write() -> None:
    conn = _PostgresConn(
        existing_row=_relation_row(
            metadata={"evidence_links": [_relation_link(document_id=str(OTHER_DOC_ID))]},
            document_id=OTHER_DOC_ID,
        )
    )
    writer = _writer(conn)

    with pytest.raises(PuppyGraphError, match="evidence_links merge document_id mismatch"):
        await writer.create_relation(_relation(metadata={"evidence_links": [_relation_link()]}))

    assert conn.inserted_relation is None
    assert conn.updated_metadata is None


@pytest.mark.asyncio
async def test_update_relation_missing_target_rolls_back_materialized_evidence_and_returns_none() -> (
    None
):
    conn = _PostgresConn(evidence_row=NEW_EVIDENCE_ROW, existing_row=None)
    writer = _writer(conn)

    updated = await writer.update_relation(
        UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"),
        "tenant-a",
        {"metadata": {"evidence_links": [_typed_relation_link()]}},
    )

    assert updated is None
    assert conn.materialized_evidence == {}
    assert conn.updated_metadata is None
    assert "relation_update" not in conn.operations


@pytest.mark.asyncio
async def test_create_relation_other_tenant_id_collision_rolls_back_materialized_evidence() -> None:
    conn = _PostgresConn(evidence_row=NEW_EVIDENCE_ROW, existing_row=None)
    writer = _writer(conn)

    created = await writer.create_relation(
        _relation(metadata={"evidence_links": [_typed_relation_link()]})
    )

    assert created is None
    assert conn.materialized_evidence == {}
    assert conn.inserted_relation is None
    assert "relation_update" not in conn.operations
