# pyright: reportMissingImports=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false

from triple_hybrid_rag.export.wiki_contract import (
    BUNDLE_SCHEMA_VERSION,
    CANDIDATE_FACT_EXPORT_AUTHORITY,
    CONTENT_HASH_EXCLUDED_PATHS,
    EXPORT_CONTRACT_NAME,
    GRAPH_CAPS,
    JSON_SHAPE_CONTRACTS,
    LOGICAL_FILE_PATTERNS,
    MANIFEST_HASH_VOLATILE_METADATA_KEYS,
    MARKDOWN_TEMPLATE_SECTIONS,
    NON_AUTHORITATIVE_CANDIDATE_STATUSES,
    REDACTION_PROFILE,
    REQUIRED_ROOT_FILES,
    SORTING_KEYS,
    SUMMARY_MISSING_SHAPE,
    ZIP_METADATA,
    ExportObjectKind,
    JsonValue,
    WikiExportManifest,
    assign_collision_safe_slugs,
    canonical_content_hash,
    canonical_json_bytes,
    canonical_manifest_hash,
    fixture_bundle_paths,
    logical_file_path,
    normalize_markdown,
    slugify_export_title,
)


def test_fixture_bundle_paths_are_exact_and_stable() -> None:
    paths = fixture_bundle_paths(
        document_id="11111111-4444-4000-8000-000000000001",
        entity_id="22222222-4444-4000-8000-000000000002",
        relation_id="33333333-4444-4000-8000-000000000003",
        claim_id="claim_v1:sha256:abc123",
        trace_id="trace-4444",
    )

    assert paths == tuple(sorted(paths))
    assert paths == (
        "claims/claim_v1:sha256:abc123-supported-claim.md",
        "documents/11111111-4444-4000-8000-000000000001-source-document.md",
        "entities/22222222-4444-4000-8000-000000000002-canonical-entity.md",
        "graph/neighborhoods/22222222-4444-4000-8000-000000000002.json",
        "index.md",
        "manifest.json",
        "relations/33333333-4444-4000-8000-000000000003-related-to.md",
        "reports/evals/eval-gate-summary.json",
        "reports/traces/trace-4444.json",
    )
    assert REQUIRED_ROOT_FILES == ("manifest.json", "index.md")
    assert LOGICAL_FILE_PATTERNS == (
        "manifest.json",
        "index.md",
        "documents/{document_id}-{slug}.md",
        "entities/{entity_id}-{slug}.md",
        "relations/{relation_id}-{slug}.md",
        "claims/{claim_id}-{slug}.md",
        "graph/neighborhoods/{entity_id}.json",
        "reports/evals/eval-gate-summary.json",
        "reports/traces/{trace_id}.json",
    )


def test_slug_collision_behavior_is_deterministic() -> None:
    records = [
        {"id": "doc-c", "title": "Résumé"},
        {"id": "doc-a", "title": "Resume!"},
        {"id": "doc-b", "title": "resume"},
        {"id": "doc-d", "title": "///"},
    ]

    assert slugify_export_title("  Project: Phase/Two  ") == "project-phase-two"
    assert assign_collision_safe_slugs(records, "title") == {
        "doc-a": "resume",
        "doc-b": "resume--2",
        "doc-c": "resume--3",
        "doc-d": "untitled",
    }
    assert (
        logical_file_path(ExportObjectKind.DOCUMENT, "doc-a", "Project: Phase/Two")
        == "documents/doc-a-project-phase-two.md"
    )


def test_logical_file_path_rejects_path_traversal_ids() -> None:
    try:
        logical_file_path(ExportObjectKind.ENTITY, "../entity", "Entity")
    except ValueError as exc:
        assert "parent traversal" in str(exc)
    else:
        raise AssertionError("expected parent traversal rejection")


def test_stable_sorting_keys_are_contractual() -> None:
    assert SORTING_KEYS == {
        "files": ("path",),
        "documents": ("document_id",),
        "entities": ("canonical_name", "entity_id"),
        "relations": ("subject_entity_id", "relation_type", "object_entity_id", "relation_id"),
        "claims": ("normalized_claim_text", "claim_id"),
        "traces": ("created_at", "trace_id"),
    }


def test_canonical_json_and_markdown_normalization_rules() -> None:
    first = canonical_json_bytes({"b": 2, "a": "é"})
    second = canonical_json_bytes({"a": "é", "b": 2})

    assert first == second == b'{"a":"\xc3\xa9","b":2}'
    assert normalize_markdown("Cafe\u0301\r\nLine 2\r\n") == "Café\nLine 2\n"


def test_generated_at_excluded_from_content_hash() -> None:
    bundle_a = {
        "manifest.json": '{"metadata":{"generated_at":"2026-05-06T12:00:00Z"}}',
        "index.md": "# Index\r\n",
        "reports/evals/eval-gate-summary.json": canonical_json_bytes({"gate": "pass"}),
    }
    bundle_b = {
        "manifest.json": '{"metadata":{"generated_at":"2026-05-07T12:00:00Z"}}',
        "index.md": "# Index\n",
        "reports/evals/eval-gate-summary.json": canonical_json_bytes({"gate": "pass"}),
    }

    assert CONTENT_HASH_EXCLUDED_PATHS == frozenset({"manifest.json"})
    assert canonical_content_hash(bundle_a) == canonical_content_hash(bundle_b)


def test_generated_at_participates_in_manifest_hash_only() -> None:
    manifest_a: dict[str, JsonValue] = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "contract": EXPORT_CONTRACT_NAME,
        "metadata": {"generated_at": "2026-05-06T12:00:00Z"},
    }
    manifest_b: dict[str, JsonValue] = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "contract": EXPORT_CONTRACT_NAME,
        "metadata": {"generated_at": "2026-05-07T12:00:00Z"},
    }

    assert MANIFEST_HASH_VOLATILE_METADATA_KEYS == frozenset({"generated_at"})
    assert canonical_manifest_hash(manifest_a) != canonical_manifest_hash(manifest_b)


def test_manifest_shape_names_schema_and_hashes() -> None:
    manifest = WikiExportManifest(
        schema_version=BUNDLE_SCHEMA_VERSION,
        contract=EXPORT_CONTRACT_NAME,
        tenant_id="tenant-a",
        content_hash="sha256:content",
        manifest_hash="sha256:manifest",
        files=({"path": "index.md", "sha256": "abc", "bytes": 8},),
        metadata={"generated_at": "2026-05-06T12:00:00Z"},
    )

    assert manifest.to_dict() == {
        "schema_version": "wiki_export.v1",
        "contract": "triple-hybrid-rag/wiki-export",
        "tenant_id": "tenant-a",
        "content_hash": "sha256:content",
        "manifest_hash": "sha256:manifest",
        "files": [{"path": "index.md", "sha256": "abc", "bytes": 8}],
        "metadata": {"generated_at": "2026-05-06T12:00:00Z"},
        "redaction_profile": "wiki_export_redaction.v1",
    }


def test_json_shape_contracts_cover_every_required_artifact_family() -> None:
    assert set(JSON_SHAPE_CONTRACTS) == {
        "manifest.json",
        "manifest_file_record",
        "document_record",
        "entity_record",
        "relation_record",
        "claim_record",
        "graph/neighborhoods/{entity_id}.json",
        "reports/evals/eval-gate-summary.json",
        "reports/traces/{trace_id}.json",
    }
    assert JSON_SHAPE_CONTRACTS["manifest.json"] == (
        "schema_version",
        "contract",
        "tenant_id",
        "content_hash",
        "manifest_hash",
        "files",
        "metadata.generated_at",
        "redaction_profile",
        "graph_caps",
        "zip_metadata",
    )
    assert JSON_SHAPE_CONTRACTS["document_record"] == (
        "document_id",
        "tenant_id",
        "title",
        "slug",
        "source_checksum",
        "summary_status",
        "summary_generation_policy",
        "chunk_ids",
        "evidence_ids",
        "claim_ids",
        "redaction_profile",
    )
    assert JSON_SHAPE_CONTRACTS["entity_record"] == (
        "entity_id",
        "tenant_id",
        "canonical_name",
        "entity_type",
        "summary_status",
        "summary_generation_policy",
        "document_ids",
        "relation_ids",
        "claim_ids",
        "redaction_profile",
    )


def test_json_shape_contracts_capture_claim_review_and_candidate_authority() -> None:
    assert JSON_SHAPE_CONTRACTS["relation_record"] == (
        "relation_id",
        "tenant_id",
        "relation_type",
        "subject_entity_id",
        "object_entity_id",
        "confidence",
        "authority",
        "document_id",
        "source_parent_id",
        "chunk_id",
        "occurrence_ids",
        "provenance_status",
        "candidate_fact_ids",
        "claim_ids",
        "evidence_ids",
        "redaction_profile",
    )
    assert JSON_SHAPE_CONTRACTS["claim_record"] == (
        "claim_id",
        "tenant_id",
        "claim_text",
        "normalized_claim_text",
        "review_status",
        "lifecycle_status",
        "authority",
        "review_required",
        "chain_summary",
        "source_document_id",
        "source_chunk_id",
        "source_span_id",
        "evidence_ids",
        "supersedes_claim_id",
        "contradicts_claim_id",
        "redaction_profile",
    )
    assert "authority" in JSON_SHAPE_CONTRACTS["claim_record"]
    assert "review_status" in JSON_SHAPE_CONTRACTS["claim_record"]
    assert "candidate_fact_ids" in JSON_SHAPE_CONTRACTS["relation_record"]


def test_json_report_shapes_define_caps_redaction_and_no_generation_policy() -> None:
    assert JSON_SHAPE_CONTRACTS["graph/neighborhoods/{entity_id}.json"] == (
        "schema_version",
        "entity_id",
        "tenant_id",
        "depth",
        "caps.max_entities_per_neighborhood",
        "caps.max_relations_per_neighborhood",
        "caps.truncation_marker",
        "entities",
        "relations",
        "claims",
        "truncated",
        "truncation_reason",
    )
    assert JSON_SHAPE_CONTRACTS["reports/evals/eval-gate-summary.json"] == (
        "schema_version",
        "tenant_id",
        "generated_from_persisted_state_only",
        "gates",
        "overall_status",
        "summary_status",
        "summary_generation_policy",
    )
    assert JSON_SHAPE_CONTRACTS["reports/traces/{trace_id}.json"] == (
        "schema_version",
        "tenant_id",
        "trace_id",
        "query_hash",
        "redacted_steps",
        "redacted_metadata",
        "claim_ids",
        "citation_ids",
        "redaction_profile",
    )
    assert "redacted_metadata" in JSON_SHAPE_CONTRACTS["reports/traces/{trace_id}.json"]
    assert (
        "summary_generation_policy" in JSON_SHAPE_CONTRACTS["reports/evals/eval-gate-summary.json"]
    )


def test_markdown_template_sections_cover_every_required_markdown_file() -> None:
    assert set(MARKDOWN_TEMPLATE_SECTIONS) == {
        "index.md",
        "documents/{document_id}-{slug}.md",
        "entities/{entity_id}-{slug}.md",
        "relations/{relation_id}-{slug}.md",
        "claims/{claim_id}-{slug}.md",
    }
    assert MARKDOWN_TEMPLATE_SECTIONS["index.md"] == (
        "# Wiki Export Index",
        "Schema Version",
        "Tenant",
        "Content Hash",
        "Documents",
        "Entities",
        "Relations",
        "Claims",
        "Reports",
        "Redaction Profile",
    )


def test_markdown_template_sections_encode_missing_summaries_and_authority() -> None:
    assert MARKDOWN_TEMPLATE_SECTIONS["documents/{document_id}-{slug}.md"] == (
        "# {title}",
        "Document Metadata",
        "Summary",
        'summary_status="missing"',
        "No LLM generation during export",
        "Chunks",
        "Evidence",
        "Claims",
    )
    assert MARKDOWN_TEMPLATE_SECTIONS["entities/{entity_id}-{slug}.md"] == (
        "# {canonical_name}",
        "Entity Metadata",
        "Summary",
        'summary_status="missing"',
        "No LLM generation during export",
        "Neighborhood",
        "Relations",
        "Claims",
    )
    assert MARKDOWN_TEMPLATE_SECTIONS["relations/{relation_id}-{slug}.md"] == (
        "# {relation_type}",
        "Relation Metadata",
        "Subject",
        "Object",
        "Authority",
        'authority="non_authoritative" for unreviewed candidates',
        "Provenance",
        "Evidence",
        "Claims",
    )
    assert MARKDOWN_TEMPLATE_SECTIONS["claims/{claim_id}-{slug}.md"] == (
        "# Claim",
        "Claim Metadata",
        "Review Status",
        "Lifecycle Status",
        "Authority",
        'authority="non_authoritative" unless reviewed authoritative state applies',
        "Source Span",
        "Evidence",
        "Supersession And Contradiction Links",
        "Related Claim Links",
    )


def test_redaction_profile_excludes_sensitive_and_cross_tenant_content() -> None:
    assert REDACTION_PROFILE.excludes == (
        "raw_provider_credentials",
        "raw_absolute_paths",
        "raw_image_bytes",
        "unredacted_trace_metadata",
        "cross_tenant_rows",
        "path_traversal_filenames",
    )
    assert (
        REDACTION_PROFILE.path_policy
        == "reject_absolute_or_parent_traversal_paths_before_manifest_entry"
    )
    assert REDACTION_PROFILE.trace_policy == "allow_only_redacted_trace_contract_fields"


def test_graph_caps_and_truncation_marker_are_deterministic() -> None:
    assert GRAPH_CAPS.max_entities_per_neighborhood == 100
    assert GRAPH_CAPS.max_relations_per_neighborhood == 250
    assert GRAPH_CAPS.max_claims_per_entity == 50
    assert GRAPH_CAPS.max_depth == 2
    assert GRAPH_CAPS.truncation_marker == "__truncated__"
    assert GRAPH_CAPS.truncation_sort_rule == "sort_by_canonical_name_then_id_before_cap"


def test_summary_missing_semantics_never_generate() -> None:
    assert SUMMARY_MISSING_SHAPE == {
        "summary_status": "missing",
        "generation_policy": "never_generate_during_export",
    }


def test_candidate_facts_export_as_non_authoritative_not_truth() -> None:
    assert NON_AUTHORITATIVE_CANDIDATE_STATUSES == frozenset(
        {"candidate_pending", "review_required", "conflict_detected"}
    )
    assert CANDIDATE_FACT_EXPORT_AUTHORITY == {
        "unreviewed_or_candidate_facts": "non_authoritative",
        "canonical_truth_policy": "never_treat_candidate_fact_as_canonical_truth",
    }


def test_deterministic_zip_metadata_contract_is_defined_without_writing_zip() -> None:
    assert ZIP_METADATA.timestamp == (1980, 1, 1, 0, 0, 0)
    assert ZIP_METADATA.compression == "ZIP_DEFLATED"
    assert ZIP_METADATA.create_system == 3
    assert ZIP_METADATA.external_attr == 0o100644 << 16
    assert ZIP_METADATA.utf8_filenames is True
    assert ZIP_METADATA.entry_order == "lexicographic_logical_path_order"
