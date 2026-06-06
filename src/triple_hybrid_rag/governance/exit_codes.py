"""Governance CLI exit-code contract."""

from __future__ import annotations

from enum import IntEnum

from triple_hybrid_rag.governance.schema import GovernanceReport


class GovernanceExitCode(IntEnum):
    """Exact numeric governance CLI exit codes."""

    PASS = 0
    FINDINGS = 1
    INVALID_USAGE_OR_CONFIG = 2
    DEPENDENCY_UNAVAILABLE = 3
    INTERNAL_ERROR = 4


_SEVERITY_RANK: dict[str, int] = {"info": 0, "warning": 1, "error": 2}


def exit_code_for_report(
    report: GovernanceReport,
    *,
    strict: bool = False,
    fail_on: str = "error",
) -> GovernanceExitCode:
    """Map a governance report to the exact CLI exit-code contract."""

    if report.status == "invalid":
        return GovernanceExitCode.INVALID_USAGE_OR_CONFIG
    if report.status == "unavailable":
        return GovernanceExitCode.DEPENDENCY_UNAVAILABLE
    if report.status == "error":
        return GovernanceExitCode.INTERNAL_ERROR

    threshold = "warning" if strict else fail_on
    threshold_rank = _SEVERITY_RANK[threshold]
    for finding in report.findings:
        if _SEVERITY_RANK.get(finding.severity, 0) >= threshold_rank:
            return GovernanceExitCode.FINDINGS
    return GovernanceExitCode.PASS


__all__ = ["GovernanceExitCode", "exit_code_for_report"]
