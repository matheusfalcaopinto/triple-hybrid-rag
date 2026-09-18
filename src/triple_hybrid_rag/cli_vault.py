"""Vault CLI adapters over the persisted export snapshot and vault services."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast
from uuid import UUID

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.export.vault_export import VaultExporter, safe_vault_path
from triple_hybrid_rag.export.vault_governance import VaultGovernance, load_agent_schema_policy
from triple_hybrid_rag.export.vault_lint import VaultLinter
from triple_hybrid_rag.export.wiki import (
    AsyncPGWikiExportSnapshotRepository,
    WikiExportSnapshot,
    WikiExportSnapshotRepository,
)
from triple_hybrid_rag.tenant import assert_tenant_scope
from triple_hybrid_rag.types import Document, FileType, IngestionStatus


def register_vault_commands(subparsers: Any, export_subparsers: Any) -> None:
    vault = export_subparsers.add_parser("vault", help="Export persisted documents to a vault")
    vault.add_argument("--tenant", required=True)
    vault.add_argument("--collection", default=None)
    vault.add_argument("--output", required=True)

    answer = export_subparsers.add_parser("answer", help="File a cited answer in a tenant vault")
    answer.add_argument("--tenant", required=True)
    answer.add_argument("--query", required=True)
    answer.add_argument("--answer-file", required=True)
    answer.add_argument("--source", action="append", required=True, dest="sources")
    answer.add_argument("--tag", action="append", default=[], dest="tags")
    answer.add_argument("--output", required=True)

    lint = subparsers.add_parser("vault-lint", help="Check links, freshness and vault structure")
    lint.add_argument("--path", required=True)
    lint.add_argument("--max-age-days", type=int, default=90)
    lint.add_argument("--json", action="store_true")

    governance = subparsers.add_parser(
        "vault-governance", help="Validate or materialize AGENT_SCHEMA.md in a tenant vault"
    )
    governance.add_argument("--tenant", required=True)
    governance.add_argument("--output", default=None)
    governance.add_argument("--materialize", action="store_true")
    governance.add_argument("--policy", action="store_true")
    governance.add_argument("--json", action="store_true")


def snapshot_documents(snapshot: WikiExportSnapshot) -> list[Document]:
    """Preserve persisted identities and source/occurrence references in notes."""
    tenant = assert_tenant_scope(snapshot.tenant_id)
    if any(row.tenant_id != tenant for row in snapshot.documents) or any(
        row.tenant_id != tenant for row in snapshot.chunks
    ):
        raise ValueError("Vault snapshot contains data from another tenant")
    documents = []
    for item in snapshot.documents:
        chunks = sorted(
            (chunk for chunk in snapshot.chunks if chunk.document_id == item.document_id),
            key=lambda chunk: (chunk.index_in_document, chunk.occurrence_id or chunk.chunk_id),
        )
        documents.append(
            Document(
                id=cast(UUID, item.document_id),
                tenant_id=tenant,
                title=item.title,
                file_path=item.source_uris[0] if item.source_uris else item.document_id,
                file_hash=item.source_checksum,
                file_type=FileType.TXT,
                collection=item.collection or "general",
                ingestion_status=IngestionStatus.COMPLETED,
                metadata={
                    "text": "\n\n".join(chunk.text for chunk in chunks),
                    "source_ids": list(item.source_ids),
                    "source_uris": list(item.source_uris),
                    "occurrence_ids": list(item.occurrence_ids),
                    "evidence_ids": list(item.evidence_ids),
                    "claim_ids": list(item.claim_ids),
                },
            )
        )
    return documents


async def run_vault_export(
    args: argparse.Namespace,
    config: RAGConfig,
    *,
    repository: WikiExportSnapshotRepository | None = None,
) -> dict[str, Any]:
    if not config.rag_vault_export_enabled:
        raise ValueError("Vault export is disabled; configure rag_vault_export_enabled")
    tenant = assert_tenant_scope(args.tenant)
    safe_vault_path(Path(args.output), tenant)
    snapshot = await (repository or AsyncPGWikiExportSnapshotRepository(config)).load_snapshot(
        tenant, args.collection
    )
    if snapshot.tenant_id != tenant:
        raise ValueError("Vault repository returned a different tenant")
    count = await VaultExporter(config).export_vault(snapshot_documents(snapshot), args.output)
    return {"tenant_id": tenant, "file_count": count, "output": str(Path(args.output).absolute())}


async def run_answer_export(args: argparse.Namespace, config: RAGConfig) -> dict[str, Any]:
    if not config.rag_vault_answer_filing_enabled:
        raise ValueError("Answer filing is disabled; configure rag_vault_answer_filing_enabled")
    tenant = assert_tenant_scope(args.tenant)
    target = safe_vault_path(Path(args.output), tenant)
    query = args.query.strip()
    sources = [source.strip() for source in args.sources if source.strip()]
    answer = Path(args.answer_file).read_text(encoding="utf-8").strip()
    if not answer or not query or not sources:
        raise ValueError("Answer filing requires non-empty answer, query and source references")
    output = await VaultExporter(config).export_answer(
        answer, query, sources, vault_dir=target, tags=args.tags
    )
    return {"tenant_id": tenant, "output": output, "source_count": len(sources)}


def run_vault_lint(args: argparse.Namespace, config: RAGConfig) -> int:
    if not config.rag_vault_lint_enabled:
        raise ValueError("Vault lint is disabled; configure rag_vault_lint_enabled")
    path = safe_vault_path(Path(args.path))
    if not path.is_dir():
        raise ValueError("Vault path must be an existing directory")
    if args.max_age_days < 1:
        raise ValueError("max-age-days must be positive")
    if any(entry.is_symlink() for entry in path.rglob("*")):
        raise ValueError("Vault lint refuses symbolic links outside its declared input tree")
    linter = VaultLinter(config)
    issues = [
        *linter.check_broken_links(path),
        *linter.check_stale_content(path, max_age_days=args.max_age_days),
        *linter.check_structure(path),
    ]
    payload = {"path": str(path), "issue_count": len(issues), "issues": issues}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for issue in issues:
            print(f"{issue['file']}:{issue['line']}: {issue['type']}: {issue['message']}")
        print(f"Vault lint: {len(issues)} issue(s)")
    return 1 if issues else 0


async def run_vault_governance(args: argparse.Namespace, config: RAGConfig) -> dict[str, Any]:
    tenant = assert_tenant_scope(args.tenant)
    output = Path(args.output or config.rag_vault_export_dir)
    tenant_vault = safe_vault_path(output, tenant)
    if args.policy:
        return {
            "tenant_id": tenant,
            "enabled": config.rag_vault_governance_enabled,
            "policy": load_agent_schema_policy(),
        }
    governance = VaultGovernance(config)
    materialized: dict[str, Any] | None = None
    if args.materialize:
        materialized = governance.materialize_agent_schema(tenant_vault, tenant_id=tenant)
    report = governance.enforce_policy(tenant_vault)
    return {
        "tenant_id": tenant,
        "enabled": config.rag_vault_governance_enabled,
        "vault_path": str(tenant_vault),
        "materialized": materialized,
        "report": report,
    }
