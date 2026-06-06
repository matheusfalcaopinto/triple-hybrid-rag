# pyright: reportMissingImports=false

"""Read-only eval gate status checks for governance CLI."""

from __future__ import annotations

from typing import Any

from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY
from triple_hybrid_rag.governance.read_only_db import (
    GovernanceDependencyUnavailableError,
    fetch_read_only,
    fetchrow_read_only,
    row_value,
    run_async_check,
    run_read_only_transaction,
)
from triple_hybrid_rag.governance.schema import GovernanceFinding, GovernanceReport

_PASSING_STATUSES = {"pass", "passed", "passing", "ok"}
_UNKNOWN_STATUSES = {"", "not_configured", "unknown"}


def run_eval_gates(*, tenant: str, collection: str | None) -> GovernanceReport:
    """Run deterministic read-only eval gate status checks."""

    try:
        result = run_async_check(lambda: _run_eval_gates(tenant=tenant, collection=collection))
    except GovernanceDependencyUnavailableError as exc:
        return _unavailable_report(tenant=tenant, collection=collection, dependency=exc.dependency)
    return result


async def _run_eval_gates(*, tenant: str, collection: str | None) -> GovernanceReport:
    async def collect(
        connection: Any,
    ) -> tuple[dict[str, int], list[dict[str, Any]], list[GovernanceFinding]]:
        counts = await _eval_counts(connection, tenant)
        gate_rows = await _eval_gate_rows(connection, tenant)
        gate_rows = _with_capability_evidence_gate_rows(gate_rows)
        findings: list[GovernanceFinding] = []
        findings.extend(_gate_status_findings(gate_rows))
        findings.extend(_unknown_capability_gate_findings(gate_rows))
        return counts, gate_rows, _sort_findings(findings)

    (counts, gate_rows, findings), dependency = await run_read_only_transaction(
        collect, dependency_name="postgres", tenant=tenant
    )
    error_count = sum(1 for finding in findings if finding.severity == "error")
    warning_count = sum(1 for finding in findings if finding.severity == "warning")
    status_counts = _status_counts(gate_rows)
    return GovernanceReport(
        command="eval-gates",
        status="fail" if error_count else "pass",
        tenant=tenant,
        collection=collection,
        summary={
            "passed": error_count == 0,
            "finding_count": len(findings),
            "error_count": error_count,
            "warning_count": warning_count,
            "gate_count": counts["gate_count"],
            "run_count": counts["run_count"],
            "capability_gate_count": len(_capability_gate_requirements()),
            "status_counts": status_counts,
            "message": "eval gate checks passed"
            if not findings
            else "eval gate checks found findings",
        },
        findings=findings,
        dependencies=[dependency],
        metadata={
            "framework_version": "governance.v1",
            "read_only": True,
            "check_scope": "eval_gate_status",
            "tenant_scoped": True,
            "collection_scoped": collection is not None,
            "live_eval_invoked": False,
            "provider_calls_invoked": False,
            "model_calls_invoked": False,
            "persisted_gates": gate_rows,
        },
    )


async def _eval_counts(connection: Any, tenant: str) -> dict[str, int]:
    row = await fetchrow_read_only(
        connection,
        """
        SELECT
          (SELECT COUNT(*) FROM rag_eval_gates g WHERE g.tenant_id = $1) AS gate_count,
          (SELECT COUNT(*) FROM rag_eval_runs r WHERE r.tenant_id = $1) AS run_count
        """,
        tenant,
    )
    return {
        "gate_count": int(row_value(row, "gate_count", 0) or 0),
        "run_count": int(row_value(row, "run_count", 0) or 0),
    }


async def _eval_gate_rows(connection: Any, tenant: str) -> list[dict[str, Any]]:
    rows = await fetch_read_only(
        connection,
        """
        SELECT
          g.gate_id, g.name, g.status, g.required_for, g.latest_run_id,
          g.metrics, g.metadata, g.updated_at,
          r.run_id, r.suite, r.status AS run_status, r.metrics AS run_metrics,
          r.metadata AS run_metadata, r.started_at, r.completed_at
        FROM rag_eval_gates g
        LEFT JOIN rag_eval_runs r ON r.run_id = g.latest_run_id AND r.tenant_id = g.tenant_id
        WHERE g.tenant_id = $1
        ORDER BY g.name, g.gate_id
        """,
        tenant,
    )
    return [_gate_payload(row) for row in rows]


def _gate_payload(row: Any) -> dict[str, Any]:
    return {
        "gate_id": str(row_value(row, "gate_id", "unknown")),
        "name": str(row_value(row, "name", "unknown")),
        "status": _normalized_status(row_value(row, "status", "unknown")),
        "required_for": list(row_value(row, "required_for", []) or []),
        "latest_run_id": row_value(row, "latest_run_id"),
        "metrics": row_value(row, "metrics", {}) or {},
        "metadata": row_value(row, "metadata", {}) or {},
        "updated_at": _string_time(row_value(row, "updated_at")),
        "last_run": _last_run_payload(row),
    }


def _with_capability_evidence_gate_rows(gates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    existing_gate_ids = {str(gate["gate_id"]) for gate in gates}
    evidence_gates = [
        _capability_evidence_gate_payload(capability_id, capability)
        for capability_id, capability in sorted(CAPABILITY_REGISTRY.items())
        if capability.eval_gate is not None
        and capability.eval_gate.gate_id not in existing_gate_ids
        and capability.metadata is not None
        and capability.metadata.get("eval_gate_evidence_status")
    ]
    if not evidence_gates:
        return gates
    return sorted([*gates, *evidence_gates], key=lambda gate: (gate["name"], gate["gate_id"]))


def _capability_evidence_gate_payload(capability_id: str, capability: Any) -> dict[str, Any]:
    metadata = dict(capability.metadata or {})
    gate = capability.eval_gate
    gate_id = gate.gate_id if gate is not None else "unknown"
    return {
        "gate_id": gate_id,
        "name": gate_id.rsplit(".", 1)[-1],
        "status": _normalized_status(metadata.get("eval_gate_evidence_status")),
        "required_for": [capability_id],
        "latest_run_id": None,
        "metrics": {},
        "metadata": {
            "capability_id": capability_id,
            "evidence_source": metadata.get("eval_gate_evidence_source", "capability_registry"),
            "source": "capability_registry",
        },
        "updated_at": None,
        "last_run": None,
    }


def _last_run_payload(row: Any) -> dict[str, Any] | None:
    run_id = row_value(row, "run_id")
    if not run_id:
        return None
    return {
        "run_id": str(run_id),
        "suite": str(row_value(row, "suite", "")),
        "status": str(row_value(row, "run_status", "")),
        "metrics": row_value(row, "run_metrics", {}) or {},
        "metadata": row_value(row, "run_metadata", {}) or {},
        "started_at": _string_time(row_value(row, "started_at")),
        "completed_at": _string_time(row_value(row, "completed_at")),
    }


def _gate_status_findings(gates: list[dict[str, Any]]) -> list[GovernanceFinding]:
    findings: list[GovernanceFinding] = []
    for gate in gates:
        gate_id = str(gate["gate_id"])
        status = str(gate["status"])
        if status in _UNKNOWN_STATUSES:
            findings.append(
                GovernanceFinding(
                    id=f"eval_gate.{_safe_id(gate_id)}.unknown_status",
                    severity="warning",
                    code="EVAL_GATE_STATUS_UNKNOWN",
                    message="Eval gate has no persisted passing or failing state",
                    resource_type="eval_gate",
                    resource_id=gate_id,
                    location={"name": gate["name"], "status": status},
                )
            )
        elif status not in _PASSING_STATUSES:
            findings.append(
                GovernanceFinding(
                    id=f"eval_gate.{_safe_id(gate_id)}.not_passing",
                    severity="error",
                    code="EVAL_GATE_NOT_PASSING",
                    message="Eval gate persisted state is not passing",
                    resource_type="eval_gate",
                    resource_id=gate_id,
                    location={"name": gate["name"], "status": status},
                )
            )
        if gate["latest_run_id"] and gate["last_run"] is None:
            findings.append(
                GovernanceFinding(
                    id=f"eval_gate.{_safe_id(gate_id)}.missing_latest_run",
                    severity="warning",
                    code="EVAL_GATE_LATEST_RUN_MISSING",
                    message="Eval gate references a latest run that is absent in tenant scope",
                    resource_type="eval_gate",
                    resource_id=gate_id,
                    location={"latest_run_id": str(gate["latest_run_id"])},
                )
            )
    return findings


def _unknown_capability_gate_findings(gates: list[dict[str, Any]]) -> list[GovernanceFinding]:
    persisted = {str(gate["gate_id"]) for gate in gates} | {str(gate["name"]) for gate in gates}
    findings: list[GovernanceFinding] = []
    for requirement in _capability_gate_requirements():
        if requirement["gate_id"] in persisted or requirement["gate_name"] in persisted:
            continue
        findings.append(
            GovernanceFinding(
                id=f"eval_gate.{_safe_id(requirement['gate_id'])}.unknown",
                severity="warning",
                code="EVAL_GATE_UNKNOWN_FOR_CAPABILITY",
                message="Capability requires an eval gate with no persisted tenant-scoped gate row",
                resource_type="capability",
                resource_id=requirement["capability_id"],
                location=requirement,
            )
        )
    return findings


def _capability_gate_requirements() -> list[dict[str, str]]:
    requirements: list[dict[str, str]] = []
    for capability_id, capability in sorted(CAPABILITY_REGISTRY.items()):
        if capability.eval_gate is None:
            continue
        gate_id = capability.eval_gate.gate_id
        gate_name = gate_id.rsplit(".", 1)[-1]
        requirements.append(
            {
                "capability_id": capability_id,
                "gate_id": gate_id,
                "gate_name": gate_name,
                "required_status": capability.eval_gate.required_status,
            }
        )
    return requirements


def _status_counts(gates: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for gate in gates:
        status = str(gate["status"])
        counts[status] = counts.get(status, 0) + 1
    return dict(sorted(counts.items()))


def _unavailable_report(
    *, tenant: str, collection: str | None, dependency: dict[str, Any]
) -> GovernanceReport:
    return GovernanceReport(
        command="eval-gates",
        status="unavailable",
        tenant=tenant,
        collection=collection,
        summary={
            "passed": False,
            "finding_count": 1,
            "dependency_count": 1,
            "message": "eval gate checks could not run because a required dependency is unavailable",
        },
        findings=[
            GovernanceFinding(
                id="eval_gate.dependency.postgres.unavailable",
                severity="error",
                code="EVAL_GATE_DEPENDENCY_UNAVAILABLE",
                message="Required PostgreSQL dependency is unavailable for eval gate checks",
                resource_type="dependency",
                resource_id="postgres",
            )
        ],
        dependencies=[dependency],
        metadata={"framework_version": "governance.v1", "read_only": True},
    )


def _normalized_status(value: Any) -> str:
    return str(value or "unknown").strip().lower()


def _string_time(value: Any) -> str | None:
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return str(value.isoformat())
    return str(value)


def _safe_id(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in value)


def _sort_findings(findings: list[GovernanceFinding]) -> list[GovernanceFinding]:
    return sorted(findings, key=lambda finding: (finding.code, finding.resource_type, finding.id))


__all__ = ["run_eval_gates"]
