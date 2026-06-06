# pyright: reportMissingImports=false

"""Deterministic export contract surfaces."""

from typing import TYPE_CHECKING, cast

from .wiki_contract import (
    BUNDLE_SCHEMA_VERSION,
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
    ZIP_METADATA,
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

if TYPE_CHECKING:
    from .wiki import (
        AsyncPGWikiExportSnapshotRepository,
        WikiCandidateFactSnapshot,
        WikiChunkSnapshot,
        WikiCitationSnapshot,
        WikiClaimSnapshot,
        WikiDocumentSnapshot,
        WikiEntitySnapshot,
        WikiEvalGateSnapshot,
        WikiEvidenceSnapshot,
        WikiExportBundle,
        WikiExportService,
        WikiExportSnapshot,
        WikiExportSnapshotRepository,
        WikiLogicalFile,
        WikiRelationSnapshot,
        WikiTraceSnapshot,
        build_wiki_export_bundle,
    )

_WIKI_EXPORTS = {
    "AsyncPGWikiExportSnapshotRepository",
    "WikiCandidateFactSnapshot",
    "WikiChunkSnapshot",
    "WikiCitationSnapshot",
    "WikiClaimSnapshot",
    "WikiDocumentSnapshot",
    "WikiEntitySnapshot",
    "WikiEvalGateSnapshot",
    "WikiEvidenceSnapshot",
    "WikiExportBundle",
    "WikiExportService",
    "WikiExportSnapshot",
    "WikiExportSnapshotRepository",
    "WikiLogicalFile",
    "WikiRelationSnapshot",
    "WikiTraceSnapshot",
    "build_wiki_export_bundle",
}


def __getattr__(name: str) -> object:
    if name in _WIKI_EXPORTS:
        from . import wiki

        value = cast(object, getattr(wiki, name))
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BUNDLE_SCHEMA_VERSION",
    "CONTENT_HASH_EXCLUDED_PATHS",
    "EXPORT_CONTRACT_NAME",
    "GRAPH_CAPS",
    "JSON_SHAPE_CONTRACTS",
    "LOGICAL_FILE_PATTERNS",
    "MANIFEST_HASH_VOLATILE_METADATA_KEYS",
    "MARKDOWN_TEMPLATE_SECTIONS",
    "NON_AUTHORITATIVE_CANDIDATE_STATUSES",
    "REDACTION_PROFILE",
    "REQUIRED_ROOT_FILES",
    "ZIP_METADATA",
    "WikiExportManifest",
    "WikiExportBundle",
    "WikiExportService",
    "WikiExportSnapshot",
    "WikiExportSnapshotRepository",
    "WikiLogicalFile",
    "AsyncPGWikiExportSnapshotRepository",
    "WikiCandidateFactSnapshot",
    "WikiCitationSnapshot",
    "WikiClaimSnapshot",
    "WikiChunkSnapshot",
    "WikiDocumentSnapshot",
    "WikiEntitySnapshot",
    "WikiEvalGateSnapshot",
    "WikiEvidenceSnapshot",
    "WikiRelationSnapshot",
    "WikiTraceSnapshot",
    "assign_collision_safe_slugs",
    "build_wiki_export_bundle",
    "canonical_content_hash",
    "canonical_json_bytes",
    "canonical_manifest_hash",
    "fixture_bundle_paths",
    "logical_file_path",
    "normalize_markdown",
    "slugify_export_title",
]
