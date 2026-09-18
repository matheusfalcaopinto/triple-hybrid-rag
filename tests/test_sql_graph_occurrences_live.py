"""Live SQL graph occurrence provenance regression.

Runs only when THR_SQL_GRAPH_OCCURRENCES_LIVE_DSN points at an isolated
synthetic PostgreSQL database. The test seeds exact generated tenants through
TenantScopedPool using the restricted runtime role, verifies occurrence-aware
SQLGraphStoreAdapter results, and cleans up only those generated tenants.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlparse
from uuid import UUID, uuid4

import asyncpg
import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.graph.backends import SQLGraphStoreAdapter
from triple_hybrid_rag.retrieval.service import CanonicalRetrievalService
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.types import Modality, QueryPlan, SearchChannel, SearchResult

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

_PREFIX = "sql_graph_occ_live_"
_EXPECTED_DB_ENV = "THR_SQL_GRAPH_OCCURRENCES_LIVE_EXPECTED_DB"
_DSN_ENV = "THR_SQL_GRAPH_OCCURRENCES_LIVE_DSN"
_TABLES = (
    "rag_entity_mentions",
    "rag_entities",
    "rag_chunk_occurrences",
    "rag_child_chunks",
    "rag_parent_chunks",
    "rag_document_collections",
    "rag_document_sources",
    "rag_documents",
)


@dataclass(frozen=True)
class FixtureIds:
    run_id: str
    tenant_a: str
    tenant_b: str
    doc_a: UUID
    doc_b: UUID
    parent_a: UUID
    parent_b: UUID
    shared_child: UUID
    occurrence_a: UUID
    occurrence_b: UUID
    legacy_child: UUID
    legacy_parent: UUID
    legacy_doc: UUID
    entity: UUID
    mention_b: UUID
    legacy_mention: UUID


class OverbroadGraphStore:
    """Fake graph adapter that intentionally ignores collection filters."""

    def __init__(self, ids: FixtureIds) -> None:
        self.ids = ids
        self.calls: list[dict[str, Any]] = []

    async def search_graph(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        self.calls.append(
            {
                "query": query,
                "tenant_id": tenant_id,
                "top_k": top_k,
                "filters": dict(filters or {}),
            }
        )
        results: list[SearchResult] = []
        for document_id, parent_id, occurrence_id, page, source in (
            (
                self.ids.doc_a,
                self.ids.parent_a,
                self.ids.occurrence_a,
                1,
                "fake://overbroad/doc-a",
            ),
            (
                self.ids.doc_b,
                self.ids.parent_b,
                self.ids.occurrence_b,
                7,
                "fake://overbroad/doc-b",
            ),
        ):
            result = SearchResult(
                chunk_id=self.ids.shared_child,
                occurrence_id=occurrence_id,
                parent_id=parent_id,
                document_id=document_id,
                text="SharedEntity appears in repeated physical content.",
                page=page,
                modality=Modality.TEXT,
                source_channel=SearchChannel.GRAPH,
            )
            result.graph_score = 1.0
            result.metadata.update(
                {
                    "provider": "fake-overbroad-graph-store",
                    "source_uri": source,
                    "tenant_id": tenant_id,
                }
            )
            results.append(result)
        return results


def _dsn_location(dsn: str) -> tuple[str, int | None, str]:
    parsed = urlparse(dsn)
    return (parsed.hostname or "", parsed.port, parsed.path.lstrip("/"))


def _assert_expected_database(dsn: str) -> None:
    expected_db = os.getenv(_EXPECTED_DB_ENV, "thr_completion")
    host, port, database = _dsn_location(dsn)
    if not host or database != expected_db or port != 55439:
        pytest.skip(
            "live SQL graph occurrence proof requires the isolated synthetic "
            "PostgreSQL host on port 55439"
        )


@asynccontextmanager
async def _live_pool() -> AsyncIterator[asyncpg.Pool]:
    dsn = os.getenv(_DSN_ENV, "").strip()
    if not dsn:
        pytest.skip(f"set {_DSN_ENV} to an isolated synthetic PostgreSQL DSN")
    _assert_expected_database(dsn)
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    try:
        yield pool
    finally:
        await pool.close()


def _serialise_result(result: Any) -> dict[str, Any]:
    return {
        "chunk_id": str(result.chunk_id),
        "occurrence_id": str(result.occurrence_id) if result.occurrence_id else None,
        "parent_id": str(result.parent_id),
        "document_id": str(result.document_id),
        "text": result.text,
        "page": result.page,
        "metadata": dict(result.metadata),
    }


async def _current_setting(conn: Any) -> str | None:
    return await conn.fetchval("SELECT NULLIF(current_setting('app.tenant_id', true), '')")


async def _cleanup(conn: asyncpg.Connection, tenant_id: str) -> None:
    for table in _TABLES:
        await conn.execute(f"DELETE FROM {table} WHERE tenant_id = $1", tenant_id)


async def _count_rows(conn: asyncpg.Connection, tenant_id: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for table in _TABLES:
        counts[table] = await conn.fetchval(
            f"SELECT count(*) FROM {table} WHERE tenant_id = $1", tenant_id
        )
    return counts


async def _seed(conn: asyncpg.Connection, run_id: str) -> FixtureIds:
    ids = FixtureIds(
        run_id=run_id,
        tenant_a=f"{run_id}_tenant_a",
        tenant_b=f"{run_id}_tenant_b",
        doc_a=uuid4(),
        doc_b=uuid4(),
        parent_a=uuid4(),
        parent_b=uuid4(),
        shared_child=uuid4(),
        occurrence_a=uuid4(),
        occurrence_b=uuid4(),
        legacy_child=uuid4(),
        legacy_parent=uuid4(),
        legacy_doc=uuid4(),
        entity=uuid4(),
        mention_b=uuid4(),
        legacy_mention=uuid4(),
    )
    await _cleanup(conn, ids.tenant_a)
    await conn.execute(
        """
        INSERT INTO rag_documents(
            id, tenant_id, hash_sha256, file_name, file_path, mime_type,
            collection, title, ingestion_status, metadata, source_id,
            source_kind, canonical_source
        ) VALUES
        ($1,$2,$3,'doc-a.md','/synthetic/doc-a.md','text/markdown',
         'collection-a','Doc A','completed',$4,'source-a','file',
         'file:///synthetic/doc-a.md'),
        ($5,$2,$6,'doc-b.md','/synthetic/doc-b.md','text/markdown',
         'collection-b','Doc B','completed',$7,'source-b','file',
         'file:///synthetic/doc-b.md'),
        ($8,$2,$9,'legacy.md','/synthetic/legacy.md','text/markdown',
         'collection-a','Legacy','completed',$10,'legacy-source','file',
         'file:///synthetic/legacy.md')
        """,
        ids.doc_a,
        ids.tenant_a,
        f"{run_id}-doc-a",
        json.dumps({"test_run": run_id, "role": "doc-a"}),
        ids.doc_b,
        f"{run_id}-doc-b",
        json.dumps({"test_run": run_id, "role": "doc-b"}),
        ids.legacy_doc,
        f"{run_id}-legacy",
        json.dumps({"test_run": run_id, "role": "legacy"}),
    )
    await conn.executemany(
        """
        INSERT INTO rag_document_collections(tenant_id, document_id, collection)
        VALUES($1,$2,$3) ON CONFLICT DO NOTHING
        """,
        [
            (ids.tenant_a, ids.doc_a, "collection-a"),
            (ids.tenant_a, ids.doc_b, "collection-b"),
            (ids.tenant_a, ids.legacy_doc, "collection-a"),
        ],
    )
    await conn.executemany(
        """
        INSERT INTO rag_parent_chunks(
            id, document_id, tenant_id, index_in_document, text, token_count,
            page_start, page_end, section_heading, metadata
        ) VALUES($1,$2,$3,$4,$5,10,$6,$6,$7,$8::jsonb)
        """,
        [
            (
                ids.parent_a,
                ids.doc_a,
                ids.tenant_a,
                0,
                "Parent A mentions SharedEntity",
                1,
                "A",
                json.dumps({"test_run": run_id}),
            ),
            (
                ids.parent_b,
                ids.doc_b,
                ids.tenant_a,
                0,
                "Parent B mentions SharedEntity",
                7,
                "B",
                json.dumps({"test_run": run_id}),
            ),
            (
                ids.legacy_parent,
                ids.legacy_doc,
                ids.tenant_a,
                0,
                "Legacy parent mentions SharedEntity",
                3,
                "legacy",
                json.dumps({"test_run": run_id}),
            ),
        ],
    )
    await conn.executemany(
        """
        INSERT INTO rag_child_chunks(
            id, parent_id, document_id, tenant_id, index_in_parent, text,
            token_count, start_char_offset, end_char_offset, page, modality,
            content_hash, metadata
        ) VALUES($1,$2,$3,$4,$5,$6,8,$7,$8,$9,'text',$10,$11::jsonb)
        """,
        [
            (
                ids.shared_child,
                ids.parent_a,
                ids.doc_a,
                ids.tenant_a,
                0,
                "SharedEntity appears in repeated physical content.",
                0,
                46,
                1,
                f"{run_id}-shared-content",
                json.dumps(
                    {
                        "source_uri": "file:///synthetic/physical-doc-a.md",
                        "test_run": run_id,
                    }
                ),
            ),
            (
                ids.legacy_child,
                ids.legacy_parent,
                ids.legacy_doc,
                ids.tenant_a,
                0,
                "SharedEntity appears in legacy original document.",
                5,
                49,
                3,
                f"{run_id}-legacy-content",
                json.dumps({"source_uri": "file:///synthetic/legacy.md", "test_run": run_id}),
            ),
        ],
    )
    await conn.executemany(
        """
        INSERT INTO rag_chunk_occurrences(
            id, tenant_id, occurrence_key, document_id, parent_id, chunk_id,
            index_in_document, index_in_parent, chunker_version,
            start_char_offset, end_char_offset, page, metadata
        ) VALUES($1,$2,$3,$4,$5,$6,$7,$8,'live-test-v1',$9,$10,$11,$12::jsonb)
        """,
        [
            (
                ids.occurrence_a,
                ids.tenant_a,
                f"{run_id}:doc-a:0",
                ids.doc_a,
                ids.parent_a,
                ids.shared_child,
                0,
                0,
                0,
                46,
                1,
                json.dumps(
                    {
                        "source_uri": "file:///synthetic/doc-a-occurrence.md",
                        "test_run": run_id,
                    }
                ),
            ),
            (
                ids.occurrence_b,
                ids.tenant_a,
                f"{run_id}:doc-b:0",
                ids.doc_b,
                ids.parent_b,
                ids.shared_child,
                0,
                0,
                0,
                46,
                7,
                json.dumps(
                    {
                        "source_uri": "file:///synthetic/doc-b-occurrence.md",
                        "test_run": run_id,
                    }
                ),
            ),
        ],
    )
    await conn.execute(
        """
        INSERT INTO rag_entities(
            id, tenant_id, document_id, entity_type, name, canonical_name,
            description, metadata
        ) VALUES(
            $1,$2,$3,'TEST_ENTITY','SharedEntity','SharedEntity',
            'synthetic SQL graph occurrence test',$4::jsonb
        )
        """,
        ids.entity,
        ids.tenant_a,
        ids.doc_b,
        json.dumps({"test_run": run_id}),
    )
    await conn.executemany(
        """
        INSERT INTO rag_entity_mentions(
            id, tenant_id, entity_id, parent_chunk_id, child_chunk_id,
            document_id, mention_text, confidence, char_start, char_end
        ) VALUES($1,$2,$3,$4,$5,$6,'SharedEntity',0.99,0,12)
        """,
        [
            (ids.mention_b, ids.tenant_a, ids.entity, ids.parent_b, ids.shared_child, ids.doc_b),
            (
                ids.legacy_mention,
                ids.tenant_a,
                ids.entity,
                ids.legacy_parent,
                ids.legacy_child,
                None,
            ),
        ],
    )
    return ids


async def _canonical_graph_candidate_proof(
    pool: asyncpg.Pool, ids: FixtureIds, *, callback: bool = False
) -> dict[str, Any]:
    fake_store = OverbroadGraphStore(ids)
    service = CanonicalRetrievalService(
        config=RAGConfig(_env_file=None, rag_graph_top_k=10),  # type: ignore[call-arg]
        pool=pool,
        graph_store=None if callback else fake_store,
        graph_search_fn=fake_store.search_graph if callback else None,
    )
    plan = QueryPlan(
        original_query="SharedEntity",
        keywords=["SharedEntity"],
        graph_top_k=10,
        requires_graph=True,
    )
    collection_b = await service._graph_candidates(
        plan, "SharedEntity", ids.tenant_a, collection="collection-b"
    )
    unknown = await service._graph_candidates(
        plan, "SharedEntity", ids.tenant_a, collection="unknown"
    )
    b_rows = [_serialise_result(result) for result in collection_b]
    unknown_rows = [_serialise_result(result) for result in unknown]

    assert len(b_rows) == 1, b_rows
    selected = b_rows[0]
    assert selected["document_id"] == str(ids.doc_b)
    assert selected["document_id"] != str(ids.doc_a)
    assert selected["parent_id"] == str(ids.parent_b)
    assert selected["occurrence_id"] == str(ids.occurrence_b)
    assert selected["page"] == 7
    assert selected["metadata"]["source_uri"] == "file:///synthetic/doc-b-occurrence.md"
    assert selected["metadata"]["char_start"] == 0
    assert unknown_rows == []

    return {
        "adapter": "fake-overbroad-graph-store",
        "calls": fake_store.calls,
        "collection_b": b_rows,
        "unknown": unknown_rows,
        "checks": {
            "canonical_collection_b_excludes_docA": True,
            "canonical_collection_b_hydrates_docB_occurrenceB": True,
            "canonical_unknown_collection_empty": True,
        },
    }


async def _assert_no_residual_rows(pool: asyncpg.Pool, tenant_id: str) -> None:
    async with TenantScopedPool(pool).for_tenant(tenant_id).acquire() as conn:
        counts = await _count_rows(conn, tenant_id)
    assert all(value == 0 for value in counts.values()), counts


async def test_sql_graph_adapter_reads_selected_occurrence_provenance_live() -> None:
    async with _live_pool() as pool:
        run_id = f"{_PREFIX}{uuid4().hex[:12]}"
        tenant_a = f"{run_id}_tenant_a"
        ids: FixtureIds | None = None
        try:
            async with pool.acquire() as conn:
                assert await conn.fetchval("SELECT current_user")
                before_setting = await _current_setting(conn)
            async with TenantScopedPool(pool).for_tenant(tenant_a).acquire() as conn:
                ids = await _seed(conn, run_id)
                repeated_occurrence = uuid4()
                await conn.execute(
                    """
                    INSERT INTO rag_chunk_occurrences(
                        id, tenant_id, occurrence_key, document_id, parent_id, chunk_id,
                        index_in_document, index_in_parent, chunker_version,
                        start_char_offset, end_char_offset, page, metadata
                    )
                    SELECT $3, tenant_id, occurrence_key || ':repeat', document_id,
                           parent_id, chunk_id, 1, 1, chunker_version, 50, 96, 8, metadata
                    FROM rag_chunk_occurrences WHERE tenant_id = $1 AND id = $2
                    """,
                    tenant_a,
                    ids.occurrence_b,
                    repeated_occurrence,
                )
                await conn.execute(
                    """
                    INSERT INTO rag_entity_mentions(
                        id, tenant_id, entity_id, parent_chunk_id, child_chunk_id,
                        document_id, mention_text, confidence, char_start, char_end
                    ) VALUES($1, $2, $3, $4, $5, $6, 'SharedEntity', 0.99, 0, 12)
                    """,
                    uuid4(),
                    tenant_a,
                    ids.entity,
                    ids.parent_a,
                    ids.shared_child,
                    ids.doc_a,
                )

            adapter = SQLGraphStoreAdapter(pool)
            collection_b = await adapter.search_graph(
                "SharedEntity",
                tenant_id=ids.tenant_a,
                top_k=10,
                filters={"collection": "collection-b"},
            )
            collection_a = await adapter.search_graph(
                "SharedEntity",
                tenant_id=ids.tenant_a,
                top_k=10,
                filters={"collection": "collection-a"},
            )
            unknown = await adapter.search_graph(
                "SharedEntity",
                tenant_id=ids.tenant_a,
                top_k=10,
                filters={"collection": "unknown"},
            )
            tenant_b = await adapter.search_graph(
                "SharedEntity",
                tenant_id=ids.tenant_b,
                top_k=10,
                filters={"collection": "collection-b"},
            )
            b_rows = [_serialise_result(result) for result in collection_b]
            a_rows = [_serialise_result(result) for result in collection_a]
            unknown_rows = [_serialise_result(result) for result in unknown]
            tenant_b_rows = [_serialise_result(result) for result in tenant_b]

            assert len(b_rows) == 2, b_rows
            by_occurrence = {row["occurrence_id"]: row for row in b_rows}
            assert set(by_occurrence) == {str(ids.occurrence_b), str(repeated_occurrence)}
            repeated = by_occurrence[str(repeated_occurrence)]
            assert repeated["document_id"] == str(ids.doc_b)
            assert repeated["chunk_id"] == str(ids.shared_child)
            assert repeated["metadata"]["char_start"] == 50
            assert repeated["page"] == 8
            selected = by_occurrence[str(ids.occurrence_b)]
            assert selected["document_id"] == str(ids.doc_b)
            assert selected["parent_id"] == str(ids.parent_b)
            assert selected["chunk_id"] == str(ids.shared_child)
            assert selected["occurrence_id"] == str(ids.occurrence_b)
            assert selected["page"] == 7
            assert selected["metadata"]["source_uri"] == "file:///synthetic/doc-b-occurrence.md"
            assert selected["metadata"]["char_start"] == 0

            a_occurrences = {row["occurrence_id"] for row in a_rows}
            assert str(ids.occurrence_b) not in a_occurrences, a_rows
            assert str(ids.occurrence_a) in a_occurrences, a_rows
            assert unknown_rows == []
            assert tenant_b_rows == []

            legacy_rows = [row for row in a_rows if row["chunk_id"] == str(ids.legacy_child)]
            assert len(legacy_rows) == 1, a_rows
            legacy = legacy_rows[0]
            assert legacy["document_id"] == str(ids.legacy_doc)
            assert legacy["parent_id"] == str(ids.legacy_parent)
            assert legacy["occurrence_id"] is None

            async with pool.acquire() as conn:
                raw_between_setting = await _current_setting(conn)
            async with TenantScopedPool(pool).for_tenant(ids.tenant_a).acquire() as scoped_conn:
                scoped_setting = await _current_setting(scoped_conn)
            async with pool.acquire() as conn:
                final_setting = await _current_setting(conn)

            assert before_setting is None
            assert raw_between_setting is None
            assert scoped_setting == ids.tenant_a
            assert final_setting is None

            canonical_graph = await _canonical_graph_candidate_proof(pool, ids)
            await _canonical_graph_candidate_proof(pool, ids, callback=True)
            invalid = SearchResult(
                document_id=ids.doc_b,
                parent_id=ids.parent_b,
                chunk_id=ids.shared_child,
                occurrence_id=ids.occurrence_a,
                text="same physical content with a foreign document occurrence",
            )
            invalid_service = CanonicalRetrievalService(
                config=RAGConfig(_env_file=None),
                pool=pool,
                graph_search_fn=lambda _query, **_options: [invalid],
            )
            assert (
                await invalid_service._graph_candidates(
                    QueryPlan(keywords=["SharedEntity"]),
                    "SharedEntity",
                    ids.tenant_a,
                    collection="collection-b",
                )
                == []
            )
            async with TenantScopedPool(pool).for_tenant(ids.tenant_a).acquire() as conn:
                await conn.execute(
                    "UPDATE rag_documents SET metadata = metadata || "
                    '\'{"obsidian": {"stale": true}}\'::jsonb WHERE tenant_id = $1 AND id = $2',
                    ids.tenant_a,
                    ids.doc_b,
                )
            stale = await adapter.search_graph(
                "SharedEntity",
                tenant_id=ids.tenant_a,
                top_k=10,
                filters={"collection": "collection-b"},
            )
            active = await adapter.search_graph(
                "SharedEntity",
                tenant_id=ids.tenant_a,
                top_k=10,
            )
            assert stale == []
            assert any(result.document_id == ids.doc_a for result in active)
            assert all(result.document_id != ids.doc_b for result in active)
            for callback in (False, True):
                store = OverbroadGraphStore(ids)
                service = CanonicalRetrievalService(
                    config=RAGConfig(_env_file=None),
                    pool=pool,
                    graph_store=None if callback else store,
                    graph_search_fn=store.search_graph if callback else None,
                )
                scoped = await service._graph_candidates(
                    QueryPlan(keywords=["SharedEntity"]),
                    "SharedEntity",
                    ids.tenant_a,
                )
                assert scoped and all(result.document_id != ids.doc_b for result in scoped)

            proof = {
                "checks": {
                    "collection_b_docB_occurrenceB": True,
                    "collection_a_excludes_docB": True,
                    "unknown_excludes_docB": True,
                    "tenant_b_empty": True,
                    "repeated_occurrence_ids_distinct": True,
                    "legacy_null_mention_only_child_original_doc": True,
                    "source_context_clean_after_rawpool_reuse": True,
                    **canonical_graph["checks"],
                },
                "canonical_graph_candidates": canonical_graph,
                "fixture": asdict(ids),
                "module_binding": {
                    "graph_backends": sys.modules["triple_hybrid_rag.graph.backends"].__file__,
                    "sql_fallback": sys.modules["triple_hybrid_rag.graph.sql_fallback"].__file__,
                    "retrieval_service": sys.modules[
                        "triple_hybrid_rag.retrieval.service"
                    ].__file__,
                },
                "collection_b": b_rows,
                "collection_a": a_rows,
                "unknown": unknown_rows,
                "tenant_b": tenant_b_rows,
                "source_context": {
                    "before_raw_pool": before_setting,
                    "raw_between_scopes": raw_between_setting,
                    "during_scoped": scoped_setting,
                    "after_raw_pool_reuse": final_setting,
                },
            }
            if evidence_path := os.getenv("THR_SQL_GRAPH_OCCURRENCES_LIVE_EVIDENCE"):
                with open(evidence_path, "w", encoding="utf-8") as handle:
                    json.dump(proof, handle, indent=2, sort_keys=True, default=str)
                    handle.write("\n")
        finally:
            if ids is not None:
                async with TenantScopedPool(pool).for_tenant(ids.tenant_a).acquire() as conn:
                    await _cleanup(conn, ids.tenant_a)
                await _assert_no_residual_rows(pool, ids.tenant_a)
