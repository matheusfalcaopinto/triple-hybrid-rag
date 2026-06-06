"""Stable governance output schemas."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Literal

from triple_hybrid_rag.governance.redaction import (
    redact_governance_message,
    redact_governance_value,
)

FindingSeverity = Literal["info", "warning", "error"]
ReportStatus = Literal["pass", "fail", "invalid", "unavailable", "error"]


@dataclass(frozen=True)
class GovernanceFinding:
    """One governance finding in the stable CLI schema."""

    id: str
    severity: FindingSeverity
    code: str
    message: str
    resource_type: str
    resource_id: str
    location: Any | None = None

    def to_ordered_dict(self) -> OrderedDict[str, Any]:
        """Return the stable ordered finding schema."""

        payload: OrderedDict[str, Any] = OrderedDict()
        payload["id"] = self.id
        payload["severity"] = self.severity
        payload["code"] = self.code
        payload["message"] = redact_governance_message(self.message)
        payload["resource_type"] = self.resource_type
        payload["resource_id"] = self.resource_id
        if self.location is not None:
            payload["location"] = redact_governance_value(self.location)
        return payload


@dataclass(frozen=True)
class GovernanceReport:
    """Stable governance command report schema."""

    command: str
    status: ReportStatus
    tenant: str
    collection: str | None
    summary: dict[str, Any]
    findings: list[GovernanceFinding] = field(default_factory=list)
    dependencies: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_ordered_dict(self) -> OrderedDict[str, Any]:
        """Return stable ordered report keys for JSON and human rendering."""

        payload: OrderedDict[str, Any] = OrderedDict()
        payload["command"] = self.command
        payload["status"] = self.status
        payload["tenant"] = self.tenant
        payload["collection"] = self.collection
        payload["summary"] = redact_governance_value(self.summary)
        payload["findings"] = [finding.to_ordered_dict() for finding in self.findings]
        payload["dependencies"] = redact_governance_value(self.dependencies)
        payload["metadata"] = redact_governance_value(self.metadata)
        return payload


__all__ = ["FindingSeverity", "GovernanceFinding", "GovernanceReport", "ReportStatus"]
