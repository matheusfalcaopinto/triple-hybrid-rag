"""Governance report renderers."""

from __future__ import annotations

import json
from typing import Any

from triple_hybrid_rag.governance.redaction import redact_governance_value
from triple_hybrid_rag.governance.schema import GovernanceReport


def render_governance_json(report: GovernanceReport) -> str:
    """Render a governance report as deterministic JSON."""

    payload = redact_governance_value(report.to_ordered_dict())
    return json.dumps(payload, indent=2, ensure_ascii=True) + "\n"


def render_governance_human(report: GovernanceReport) -> str:
    """Render a governance report as redacted human-readable text."""

    redacted = redact_governance_value(report.to_ordered_dict())
    lines = [
        f"Governance {redacted['command']}: {redacted['status']}",
        f"Tenant: {redacted['tenant']}",
        f"Collection: {redacted['collection'] or 'all'}",
        f"Summary: {_stringify(redacted['summary'])}",
    ]
    findings = redacted["findings"]
    if findings:
        lines.append("Findings:")
        for finding in findings:
            lines.append(
                "- "
                f"{finding['severity']} {finding['code']} {finding['resource_type']} "
                f"{finding['resource_id']}: {finding['message']}"
            )
    else:
        lines.append("Findings: none")
    dependencies = redacted["dependencies"]
    if dependencies:
        lines.append(f"Dependencies: {_stringify(dependencies)}")
    return "\n".join(lines) + "\n"


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, ensure_ascii=True)


__all__ = ["render_governance_human", "render_governance_json"]
