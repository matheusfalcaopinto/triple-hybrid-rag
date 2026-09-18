# pyright: reportMissingImports=false, reportMissingTypeStubs=false, reportUnannotatedClassAttribute=false, reportUnusedCallResult=false, reportAny=false

import copy
import json

import pytest

from triple_hybrid_rag.export.wiki import (
    WikiChunkSnapshot,
    WikiClaimSnapshot,
    WikiDocumentSnapshot,
    WikiEntitySnapshot,
    WikiEvalGateSnapshot,
    WikiExportService,
    WikiExportSnapshot,
    WikiTraceSnapshot,
    build_wiki_export_bundle,
)
from triple_hybrid_rag.export.wiki_contract import ExportObjectKind, logical_file_path

RAW_SECRET = "sk-wiki-export-secret-123456789"
RAW_PATH = "/mnt/private/corpus/source.pdf"
RAW_IMAGE = "base64-raw-image-bytes-secret"
RAW_QUERY = "tenant question containing confidential text"
SCRIPT_TEXT = "<script>alert(1)</script>"


def _security_snapshot() -> WikiExportSnapshot:
    return WikiExportSnapshot(
        tenant_id="tenant-a",
        collection="general",
        documents=(
            WikiDocumentSnapshot(
                document_id="doc-safe",
                tenant_id="tenant-a",
                title=f"Security Fixture {SCRIPT_TEXT}",
                source_checksum="sha256:document",
                collection="general",
                chunk_ids=("chunk-safe",),
                claim_ids=("claim-safe",),
                source_uris=(RAW_PATH, f"https://example.invalid/file?token={RAW_SECRET}"),
            ),
        ),
        chunks=(
            WikiChunkSnapshot(
                chunk_id="chunk-safe",
                tenant_id="tenant-a",
                document_id="doc-safe",
                text=f"Chunk treats {SCRIPT_TEXT} as untrusted source text.",
            ),
        ),
        entities=(
            WikiEntitySnapshot(
                entity_id="entity-safe",
                tenant_id="tenant-a",
                canonical_name=f"Entity {SCRIPT_TEXT}",
                entity_type="fixture",
                document_ids=("doc-safe",),
                claim_ids=("claim-safe",),
            ),
        ),
        claims=(
            WikiClaimSnapshot(
                claim_id="claim-safe",
                tenant_id="tenant-a",
                claim_text=f"Claim preserves {SCRIPT_TEXT} only as inert text.",
                normalized_claim_text="claim preserves script only as inert text",
                review_status="review_required",
                source_document_id="doc-safe",
                source_chunk_id="chunk-safe",
                source_span_id="entity-safe:span-1",
            ),
        ),
        traces=(
            WikiTraceSnapshot(
                trace_id="trace-safe",
                tenant_id="tenant-a",
                query_hash="sha256:query-hash-only",
                redacted_steps=(
                    {
                        "stage": "retrieve",
                        "source_path": RAW_PATH,
                        "api_key": RAW_SECRET,
                        "raw_image_bytes": RAW_IMAGE,
                    },
                ),
                redacted_metadata={
                    "safe_note": f"provider returned bearer {RAW_SECRET}",
                    "provider_internal_payload": "do not export",
                    "raw_query": RAW_QUERY,
                    "raw_absolute_path": RAW_PATH,
                },
                claim_ids=("claim-safe",),
                citation_ids=("citation-safe",),
                created_at="2026-05-06T00:00:00Z",
            ),
        ),
        eval_gates=(
            WikiEvalGateSnapshot(
                gate_id="gate-safe",
                tenant_id="tenant-a",
                name="retrieval_quality",
                status="passed",
                metrics={"threshold": 0.9, "secret_token": RAW_SECRET},
                metadata={"safe_path": RAW_PATH, "credential": RAW_SECRET},
            ),
        ),
    )


class _Repository:
    def __init__(self, snapshot: WikiExportSnapshot) -> None:
        self.snapshot = snapshot
        self.calls: list[tuple[str, str | None]] = []

    async def load_snapshot(self, tenant_id: str, collection: str | None) -> WikiExportSnapshot:
        self.calls.append((tenant_id, collection))
        assert tenant_id == self.snapshot.tenant_id
        return self.snapshot


def test_wiki_export_rejects_traversal_and_nested_object_ids() -> None:
    unsafe_ids = ("../entity", "/entity", "folder/entity", "folder\\entity")

    for object_id in unsafe_ids:
        with pytest.raises(ValueError):
            logical_file_path(ExportObjectKind.ENTITY, object_id, "Entity")


def test_wiki_export_sanitizes_untrusted_markdown_and_sensitive_payloads() -> None:
    bundle = build_wiki_export_bundle(_security_snapshot(), generated_at="2026-05-06T00:00:00Z")
    exported_text = "\n".join(content.decode("utf-8") for content in bundle.logical_files.values())
    markdown_text = "\n".join(
        content.decode("utf-8")
        for path, content in bundle.logical_files.items()
        if path.endswith(".md")
    )

    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in markdown_text
    assert f'"claim_text":"Claim preserves {SCRIPT_TEXT} only as inert text."' in markdown_text
    assert RAW_SECRET not in exported_text
    assert RAW_PATH not in exported_text
    assert RAW_IMAGE not in exported_text
    assert RAW_QUERY not in exported_text
    assert "provider_internal_payload" not in exported_text
    assert "source.pdf" in exported_text


def test_wiki_export_graph_caps_and_missing_summaries_are_enforced() -> None:
    snapshot = _security_snapshot()
    bundle = build_wiki_export_bundle(snapshot, generated_at="2026-05-06T00:00:00Z")
    manifest = json.loads(bundle.logical_files["manifest.json"])
    neighborhood = json.loads(bundle.logical_files["graph/neighborhoods/entity-safe.json"])

    assert manifest["metadata"]["summary_generation_policy"] == "never_generate_during_export"
    assert (
        b'summary_status="missing"'
        in bundle.logical_files["documents/doc-safe-security-fixture-script-alert-1-script.md"]
    )
    assert neighborhood["caps"]["max_entities_per_neighborhood"] == 100
    assert neighborhood["caps"]["max_relations_per_neighborhood"] == 250
    assert neighborhood["truncated"] is False


@pytest.mark.asyncio
async def test_wiki_export_service_is_read_only_and_provider_free() -> None:
    snapshot = _security_snapshot()
    before = copy.deepcopy(snapshot)
    repository = _Repository(snapshot)
    service = WikiExportService(repository=repository)

    bundle = await service.export(tenant_id="tenant-a", collection="general")

    assert repository.calls == [("tenant-a", "general")]
    assert snapshot == before
    assert bundle.tenant_id == "tenant-a"
    assert "manifest.json" in bundle.logical_files
