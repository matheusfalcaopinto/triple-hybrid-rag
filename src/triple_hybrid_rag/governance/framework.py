# pyright: reportMissingImports=false

"""Framework-only governance command runner."""

from __future__ import annotations

from typing import Final

from triple_hybrid_rag.governance.doctor import DoctorOptions, run_doctor
from triple_hybrid_rag.governance.eval_gates import run_eval_gates
from triple_hybrid_rag.governance.export_wiki import run_export_wiki_async
from triple_hybrid_rag.governance.graph_check import run_graph_check
from triple_hybrid_rag.governance.lint import run_lint
from triple_hybrid_rag.governance.provenance_check import run_provenance_check
from triple_hybrid_rag.governance.schema import GovernanceReport
from triple_hybrid_rag.governance.stale_claims import run_stale_claims

GOVERNANCE_COMMANDS: Final[tuple[str, ...]] = (
    "doctor",
    "lint",
    "graph-check",
    "provenance-check",
    "eval-gates",
    "export-wiki",
    "stale-claims",
)


def run_governance_command(
    command: str,
    *,
    tenant: str,
    collection: str | None,
    no_db: bool = False,
    probe: bool = False,
    output: str | None = None,
    format: str = "markdown",
) -> GovernanceReport:
    """Run a read-only governance v1 command."""

    if command not in GOVERNANCE_COMMANDS:
        return GovernanceReport(
            command=command,
            status="invalid",
            tenant=tenant,
            collection=collection,
            summary={"passed": False, "finding_count": 0, "message": "unknown governance command"},
            metadata={"framework_version": "governance.v1", "read_only": True},
        )

    if command == "doctor":
        return run_doctor(
            tenant=tenant,
            collection=collection,
            options=DoctorOptions(no_db=no_db, probe=probe),
        )
    if command == "lint":
        return run_lint(tenant=tenant, collection=collection)
    if command == "graph-check":
        return run_graph_check(tenant=tenant, collection=collection)
    if command == "provenance-check":
        return run_provenance_check(tenant=tenant, collection=collection)
    if command == "eval-gates":
        return run_eval_gates(tenant=tenant, collection=collection)
    if command == "stale-claims":
        return run_stale_claims(tenant=tenant, collection=collection)
    if command == "export-wiki":
        import asyncio

        return asyncio.run(
            run_export_wiki_async(
                tenant=tenant,
                collection=collection,
                format=format,
                output=output,
            )
        )

    return GovernanceReport(
        command=command,
        status="error",
        tenant=tenant,
        collection=collection,
        summary={
            "passed": False,
            "finding_count": 1,
            "message": "governance command has no dispatcher implementation",
        },
        findings=[],
        dependencies=[],
        metadata={
            "framework_version": "governance.v1",
            "read_only": True,
            "missing_dispatcher": command,
        },
    )


__all__ = ["GOVERNANCE_COMMANDS", "run_governance_command"]
