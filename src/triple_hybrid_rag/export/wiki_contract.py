"""Contract-only definitions for deterministic wiki/index export artifacts.

Feature D v1 exports are a read-only artifact contract over existing
tenant-scoped persisted state.  This module intentionally defines schemas,
paths, canonicalization, and safety rules only; exporter services, database
snapshot collection, CLI commands, API routes, zip writing, and vault writing
belong to later tasks.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import cast

type JsonValue = None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]

EXPORT_CONTRACT_NAME = "triple-hybrid-rag/wiki-export"
BUNDLE_SCHEMA_VERSION = "wiki_export.v1"

REQUIRED_ROOT_FILES: tuple[str, ...] = ("manifest.json", "index.md")

LOGICAL_FILE_PATTERNS: tuple[str, ...] = (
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

CONTENT_HASH_EXCLUDED_PATHS: frozenset[str] = frozenset({"manifest.json"})
MANIFEST_HASH_VOLATILE_METADATA_KEYS: frozenset[str] = frozenset({"generated_at"})

NON_AUTHORITATIVE_CANDIDATE_STATUSES: frozenset[str] = frozenset(
    {
        "candidate_pending",
        "review_required",
        "conflict_detected",
    }
)


class ExportObjectKind(str, Enum):
    """Logical object families with per-object wiki files."""

    DOCUMENT = "document"
    ENTITY = "entity"
    RELATION = "relation"
    CLAIM = "claim"


@dataclass(frozen=True)
class RedactionProfile:
    """Fields and value classes excluded from logical export content."""

    profile_id: str = "wiki_export_redaction.v1"
    excludes: tuple[str, ...] = (
        "raw_provider_credentials",
        "raw_absolute_paths",
        "raw_image_bytes",
        "unredacted_trace_metadata",
        "cross_tenant_rows",
        "path_traversal_filenames",
    )
    path_policy: str = "reject_absolute_or_parent_traversal_paths_before_manifest_entry"
    trace_policy: str = "allow_only_redacted_trace_contract_fields"
    markdown_policy: str = "treat_source_text_as_untrusted_markdown_text_not_executable_html"


@dataclass(frozen=True)
class GraphCaps:
    """Caps for deterministic graph neighborhood export."""

    max_entities_per_neighborhood: int = 100
    max_relations_per_neighborhood: int = 250
    max_claims_per_entity: int = 50
    max_depth: int = 2
    truncation_marker: str = "__truncated__"
    truncation_sort_rule: str = "sort_by_canonical_name_then_id_before_cap"


@dataclass(frozen=True)
class ZipMetadataContract:
    """Deterministic zip metadata rules for later serialization work."""

    timestamp: tuple[int, int, int, int, int, int] = (1980, 1, 1, 0, 0, 0)
    compression: str = "ZIP_DEFLATED"
    create_system: int = 3
    external_attr: int = 0o100644 << 16
    utf8_filenames: bool = True
    entry_order: str = "lexicographic_logical_path_order"


REDACTION_PROFILE = RedactionProfile()
GRAPH_CAPS = GraphCaps()
ZIP_METADATA = ZipMetadataContract()

JSON_SHAPE_CONTRACTS: dict[str, tuple[str, ...]] = {
    "manifest.json": (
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
    ),
    "manifest_file_record": ("path", "media_type", "bytes", "sha256", "content_role"),
    "document_record": (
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
    ),
    "entity_record": (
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
    ),
    "relation_record": (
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
    ),
    "claim_record": (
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
    ),
    "graph/neighborhoods/{entity_id}.json": (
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
    ),
    "reports/evals/eval-gate-summary.json": (
        "schema_version",
        "tenant_id",
        "generated_from_persisted_state_only",
        "gates",
        "overall_status",
        "summary_status",
        "summary_generation_policy",
    ),
    "reports/traces/{trace_id}.json": (
        "schema_version",
        "tenant_id",
        "trace_id",
        "query_hash",
        "redacted_steps",
        "redacted_metadata",
        "claim_ids",
        "citation_ids",
        "redaction_profile",
    ),
}

MARKDOWN_TEMPLATE_SECTIONS: dict[str, tuple[str, ...]] = {
    "index.md": (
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
    ),
    "documents/{document_id}-{slug}.md": (
        "# {title}",
        "Document Metadata",
        "Summary",
        'summary_status="missing"',
        "No LLM generation during export",
        "Chunks",
        "Evidence",
        "Claims",
    ),
    "entities/{entity_id}-{slug}.md": (
        "# {canonical_name}",
        "Entity Metadata",
        "Summary",
        'summary_status="missing"',
        "No LLM generation during export",
        "Neighborhood",
        "Relations",
        "Claims",
    ),
    "relations/{relation_id}-{slug}.md": (
        "# {relation_type}",
        "Relation Metadata",
        "Subject",
        "Object",
        "Authority",
        'authority="non_authoritative" for unreviewed candidates',
        "Provenance",
        "Evidence",
        "Claims",
    ),
    "claims/{claim_id}-{slug}.md": (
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
    ),
}


@dataclass(frozen=True)
class WikiExportManifest:
    """Manifest contract shape for a deterministic wiki export bundle."""

    schema_version: str
    contract: str
    tenant_id: str
    content_hash: str
    manifest_hash: str
    files: tuple[dict[str, JsonValue], ...]
    metadata: dict[str, JsonValue] = field(default_factory=dict)
    redaction_profile: str = REDACTION_PROFILE.profile_id

    def to_dict(self) -> dict[str, JsonValue]:
        """Return the canonical manifest mapping shape."""

        return {
            "schema_version": self.schema_version,
            "contract": self.contract,
            "tenant_id": self.tenant_id,
            "content_hash": self.content_hash,
            "manifest_hash": self.manifest_hash,
            "files": list(self.files),
            "metadata": dict(self.metadata),
            "redaction_profile": self.redaction_profile,
        }


_SAFE_SEGMENT_RE = re.compile(r"[^a-z0-9]+")
_EXPORT_KIND_DIRECTORIES: dict[ExportObjectKind, str] = {
    ExportObjectKind.DOCUMENT: "documents",
    ExportObjectKind.ENTITY: "entities",
    ExportObjectKind.RELATION: "relations",
    ExportObjectKind.CLAIM: "claims",
}


def _json_ready(value: object) -> JsonValue:
    if isinstance(value, ExportObjectKind):
        return value.value
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        return {str(key): _json_ready(item) for key, item in mapping.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_ready(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"Value is not JSON serializable: {value!r}")


def canonical_json_bytes(value: object) -> bytes:
    """Serialize JSON deterministically as UTF-8 with sorted keys and no whitespace."""

    payload = json.dumps(
        _json_ready(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return payload.encode("utf-8")


def normalize_markdown(markdown: str) -> str:
    """Normalize Markdown to NFC Unicode, LF newlines, and one trailing LF."""

    normalized = unicodedata.normalize("NFC", markdown).replace("\r\n", "\n").replace("\r", "\n")
    return normalized.rstrip("\n") + "\n"


def slugify_export_title(title: str, *, fallback: str = "untitled", max_length: int = 72) -> str:
    """Return a deterministic lowercase ASCII slug for logical export paths."""

    normalized = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode("ascii")
    slug = _SAFE_SEGMENT_RE.sub("-", normalized.lower()).strip("-")
    if not slug:
        slug = fallback
    return slug[:max_length].strip("-") or fallback


def assign_collision_safe_slugs(
    records: Sequence[Mapping[str, str]], title_key: str
) -> dict[str, str]:
    """Assign stable slugs, suffixing duplicate bases by sorted record id order."""

    prepared = sorted(
        (
            str(record["id"]),
            slugify_export_title(str(record.get(title_key) or record["id"])),
        )
        for record in records
    )
    counts: dict[str, int] = {}
    slugs: dict[str, str] = {}
    for record_id, base_slug in sorted(prepared, key=lambda item: (item[1], item[0])):
        counts[base_slug] = counts.get(base_slug, 0) + 1
        suffix = counts[base_slug]
        slugs[record_id] = base_slug if suffix == 1 else f"{base_slug}--{suffix}"
    return slugs


def logical_file_path(kind: ExportObjectKind, object_id: str, slug: str) -> str:
    """Build a safe logical Markdown path for an exported object."""

    safe_slug = slugify_export_title(slug)
    if object_id.startswith("/") or ".." in object_id.split("/") or "/" in object_id:
        raise ValueError("object_id must not be absolute, nested, or contain parent traversal")
    if "\\" in object_id:
        raise ValueError("object_id must not contain path separators")
    directory = _EXPORT_KIND_DIRECTORIES[kind]
    return f"{directory}/{object_id}-{safe_slug}.md"


def fixture_bundle_paths(
    *, document_id: str, entity_id: str, relation_id: str, claim_id: str, trace_id: str
) -> tuple[str, ...]:
    """Return the exact minimal fixture bundle path set in stable order."""

    paths = (
        "manifest.json",
        "index.md",
        logical_file_path(ExportObjectKind.DOCUMENT, document_id, "source-document"),
        logical_file_path(ExportObjectKind.ENTITY, entity_id, "canonical-entity"),
        logical_file_path(ExportObjectKind.RELATION, relation_id, "related-to"),
        logical_file_path(ExportObjectKind.CLAIM, claim_id, "supported-claim"),
        f"graph/neighborhoods/{entity_id}.json",
        "reports/evals/eval-gate-summary.json",
        f"reports/traces/{trace_id}.json",
    )
    return tuple(sorted(paths))


def canonical_content_hash(logical_files: Mapping[str, str | bytes]) -> str:
    """Hash deterministic logical content, excluding manifest-only volatile metadata."""

    payload: dict[str, str] = {}
    for path in sorted(logical_files):
        if path in CONTENT_HASH_EXCLUDED_PATHS:
            continue
        value = logical_files[path]
        if isinstance(value, bytes):
            payload[path] = value.decode("utf-8")
        elif path.endswith(".md"):
            payload[path] = normalize_markdown(value)
        else:
            payload[path] = value
    return f"sha256:{hashlib.sha256(canonical_json_bytes(payload)).hexdigest()}"


def canonical_manifest_hash(manifest: Mapping[str, JsonValue]) -> str:
    """Hash the canonical manifest, including manifest metadata such as generated_at."""

    return f"sha256:{hashlib.sha256(canonical_json_bytes(manifest)).hexdigest()}"


SORTING_KEYS: dict[str, tuple[str, ...]] = {
    "files": ("path",),
    "documents": ("document_id",),
    "entities": ("canonical_name", "entity_id"),
    "relations": ("subject_entity_id", "relation_type", "object_entity_id", "relation_id"),
    "claims": ("normalized_claim_text", "claim_id"),
    "traces": ("created_at", "trace_id"),
}

SUMMARY_MISSING_SHAPE: dict[str, str] = {
    "summary_status": "missing",
    "generation_policy": "never_generate_during_export",
}

CANDIDATE_FACT_EXPORT_AUTHORITY: dict[str, str] = {
    "unreviewed_or_candidate_facts": "non_authoritative",
    "canonical_truth_policy": "never_treat_candidate_fact_as_canonical_truth",
}
